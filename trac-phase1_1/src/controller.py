from __future__ import annotations
import queue
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional, Union

from .audio_input import AudioCapture, MicStatus
from .command_processor import CommandProcessor, ProcessedCommand
from .config_loader import AppConfig
from .event_models import CommandKind, Intent, ListeningState, Tone, now_iso
from .listening_engine import (CommandFinished, ListeningEngine, StateChanged, WakeDetected)
from .metrics import MetricsSnapshot, TrialMetrics, false_wakes_per_hour
from .recognizer import RecognizerError
from .state_manager import StateSnapshot
from .test_logger import (EventCsvLogger, FalseWakeEventLogger, FalseWakeRunLogger, TrialCsvLogger, TrialResult,
                          new_session_id, write_debug_wav)

_FAILURE_FOR_KIND = {CommandKind.TIMEOUT: "COMMAND_TIMEOUT", CommandKind.REJECTED: "COMMAND_REJECTED"}


class Mode(str, Enum):
    USE = "use"
    TEST = "test"
    FALSE_WAKE = "false_wake"


#=================================================================== messages for the UI
@dataclass(frozen=True)
class ModelStatus:
    ready: bool
    message: str


@dataclass(frozen=True)
class WakeEvent:
    word: str
    timestamp: str
    mode: Mode
    scored: bool            


@dataclass(frozen=True)
class CommandOutcome:
    mode: Mode
    processed: ProcessedCommand
    response_time_ms: float
    microphone_device: str
    trial: Optional[TrialResult]
    log_error: Optional[str]


@dataclass(frozen=True)
class TrialNotice:
    message: str
    tone: Tone
    trial: Optional[TrialResult]


@dataclass(frozen=True)
class FalseWakeUpdate:
    total: int            
    run_active: bool
    run_count: int
    run_elapsed_s: float
    per_hour: Optional[float]


@dataclass(frozen=True)
class Notice:
    message: str
    tone: Tone


Update = Union[ModelStatus, WakeEvent, CommandOutcome, TrialNotice, FalseWakeUpdate, Notice]


@dataclass(frozen=True)
class ListeningSnapshot:
    state: ListeningState
    wake_word: str
    command_remaining_s: float
    cooldown_remaining_s: float
    model_ready: bool
    mic_status: MicStatus


@dataclass(frozen=True)
class TrialStatus:
    expected: Intent
    wake_detected: bool
    wait_s: float         
    remaining_s: float     


@dataclass
class _Trial:
    expected: Intent
    window_start: float
    device: str
    wake_detected: bool = False
    wake_word: Optional[str] = None


@dataclass
class _Run:
    session_id: str
    condition: str
    started: float
    started_iso: str
    device: str
    count: int = 0
    last_post: float = 0.0


@dataclass
class _LastWake:
    word: str
    mode: Mode
    flagged: bool = False


class VoiceController:
    def __init__(self, config: AppConfig, processor: CommandProcessor, capture: AudioCapture,
                 engine_factory: Callable[[], ListeningEngine],
                 monotonic: Callable[[], float] = time.monotonic):
        self._cfg = config
        self._logs_dir = Path(config.settings.logging.directory)
        self._processor = processor
        self.capture = capture
        self._factory = engine_factory
        self._mono = monotonic
        self._engine: Optional[ListeningEngine] = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self.updates: "queue.Queue[Update]" = queue.Queue()
        self._engine_reset_requested: Optional[str] = None
        self._observed_dropped_chunks = capture.dropped_chunks

        self._mode = Mode.USE
        self._trial: Optional[_Trial] = None
        self._run: Optional[_Run] = None
        self._false_total = 0
        self._last_wake: Optional[_LastWake] = None
        self._wake_wall = 0.0
        self._interaction_mode = Mode.USE

        self.metrics = TrialMetrics()
        self.session_id = new_session_id()
        self.events_log = EventCsvLogger(self._logs_dir)
        self.trial_log = TrialCsvLogger(self._logs_dir, self.session_id)
        self.false_wake_log = FalseWakeEventLogger(self._logs_dir)
        self.false_run_log = FalseWakeRunLogger(self._logs_dir)

    #================================================================= lifecycle
    @property
    def model_ready(self) -> bool:
        return self._engine is not None

    @property
    def mode(self) -> Mode:
        return self._mode

    @property
    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return self._processor.snapshot

    def start(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(target=self._run_loop, name="listening-worker", daemon=True)
            self._worker.start()

    def shutdown(self) -> None:
        self._stop.set()
        self.stop_false_wake_run()
        self.capture.close()
        if self._worker is not None:
            self._worker.join(timeout=2.0)

    def _post(self, update: Update) -> None:
        self.updates.put(update)

    #==================================================================== worker
    def _run_loop(self) -> None:
        try:
            engine = self._factory()
        except RecognizerError as exc:
            self._post(ModelStatus(False, str(exc)))
            return
        except Exception as exc:
            self._post(ModelStatus(False, f"Speech engine failed to start: {exc}"))
            return
        # Finish discarding startup audio before callers can see the ready signal.
        self.capture.clear_chunks()
        generation = self.capture.generation
        self._engine = engine
        warnings = getattr(engine, "warnings", [])
        self._post(ModelStatus(True, "Speech model ready. " + " ".join(warnings)))

        while not self._stop.is_set():
            if self.capture.generation != generation:          
                generation = self.capture.generation
                self._reset_engine("Microphone changed")
            try:
                chunk: Optional[bytes] = self.capture.chunks.get(timeout=0.05)
            except queue.Empty:
                chunk = None
            now = self._mono()
            with self._lock:
                engine.command_stage_enabled = self._mode != Mode.FALSE_WAKE
                reset_reason, self._engine_reset_requested = self._engine_reset_requested, None
            dropped = self.capture.dropped_chunks
            if dropped != self._observed_dropped_chunks:
                self._observed_dropped_chunks = dropped
                reset_reason = "Audio backlog dropped; interaction reset"
                self._post(Notice("Audio processing fell behind; the current interaction was reset.", Tone.YELLOW))
            if reset_reason:
                self._reset_engine(reset_reason)
            if chunk is not None:
                try:
                    for event in engine.process_audio(chunk):
                        self._on_event(event, now)
                except Exception as exc:
                    self._post(Notice(f"Listening error: {exc}", Tone.RED))
                    self._reset_engine("Listening error")
            self._service(now)

    def _reset_engine(self, reason: str) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.reset()
            if self._trial is not None and self._trial.wake_detected:
                self._void_trial(reason)

    def _service(self, now: float) -> None:
        engine = self._engine
        with self._lock:
            trial = self._trial
            if trial and not trial.wake_detected and now >= trial.window_start + self._cfg.settings.evaluation.trial_wake_window_s:
                if self.capture.status != MicStatus.CONNECTED:
                    self._void_trial("Microphone unavailable during the trial")
                else:
                    self._record_missed_wake()
            if engine is not None and engine.state == ListeningState.COMMAND_LISTENING \
                    and self.capture.status != MicStatus.CONNECTED:
                self._reset_engine("Microphone stopped during the command")
                self._post(Notice("Microphone stopped during the command; interaction abandoned.", Tone.RED))
            run = self._run
            if run is not None and now - run.last_post >= 1.0:
                run.last_post = now
                self._post(self.false_wake_snapshot())

    #======================================================================== events
    def _on_event(self, event, now: float) -> None:
        if isinstance(event, WakeDetected):
            self._on_wake(event, now)
        elif isinstance(event, CommandFinished):
            self._on_finished(event, now)
        elif isinstance(event, StateChanged):
            pass 

    def _on_wake(self, event: WakeDetected, now: float) -> None:
        with self._lock:
            self._wake_wall = now
            self._interaction_mode = self._mode
            scored = False
            flagged = False
            if self._mode == Mode.TEST and self._trial is not None and not self._trial.wake_detected:
                self._trial.wake_detected = True
                self._trial.wake_word = event.word
                scored = True
            elif self._mode == Mode.FALSE_WAKE and self._run is not None:
                self._record_false_wake(event.word, "auto_run", now)
                flagged = True
            self._last_wake = _LastWake(event.word, self._mode, flagged)
        self._post(WakeEvent(event.word, now_iso(), self._interaction_mode, scored))

    def _on_finished(self, event: CommandFinished, now: float) -> None:
        with self._lock:
            if self._mode != self._interaction_mode:
                # A mode switch invalidates the interaction even if its final
                # recognizer event arrived before the worker handled the reset.
                self._post(Notice("Interaction cancelled because the operating mode changed.", Tone.YELLOW))
                return
            processed = self._processor.finish(event.wake_word, event.kind, event.raw_transcript, event.intent)
            response_ms = (now - self._wake_wall) * 1000.0
            mode = self._interaction_mode
            device = self.capture.device_name
            trial_result = None
            trial = self._trial if (self._trial is not None and self._trial.wake_detected) else None
            if trial is not None:
                trial_result = self._score_trial(trial, processed, response_ms)
                self._trial = None
            self.events_log.log(processed.event.to_dict(), mode.value, event.kind.value, processed.transcript,
                                processed.raw_transcript, response_ms, device)
            error = self.events_log.last_error or self.trial_log.last_error
        if event.audio is not None and self._cfg.settings.logging.save_debug_audio:
            stamp = processed.event.timestamp.replace(":", "-")
            write_debug_wav(self._logs_dir / "debug_audio" / f"{stamp}_{event.kind.value}.wav", event.audio,
                            self._cfg.settings.audio.sample_rate)
        self._post(CommandOutcome(mode, processed, response_ms, device, trial_result, error))

    #================================================================== trials
    def _score_trial(self, trial: _Trial, processed: ProcessedCommand, response_ms: float) -> TrialResult:
        passed = processed.kind == CommandKind.ACCEPTED and processed.intent == trial.expected
        if passed:
            reason = ""
        elif processed.kind == CommandKind.ACCEPTED:
            reason = "WRONG_INTENT"
        else:
            reason = _FAILURE_FOR_KIND[processed.kind]
        self.metrics.record(True, passed)
        snap = self.metrics.snapshot()
        result = TrialResult(
            snap.total_trials, processed.event.timestamp, self.session_id, trial.device, trial.expected, True,
            trial.wake_word, processed.intent, processed.transcript, "PASS" if passed else "FAIL", reason,
            response_ms, snap.wake_rate, snap.post_wake_accuracy, snap.end_to_end_accuracy,
        )
        self.trial_log.log(result)
        return result

    def _record_missed_wake(self) -> None:
        trial, self._trial = self._trial, None
        self.metrics.record(False, False)
        snap = self.metrics.snapshot()
        result = TrialResult(
            snap.total_trials, now_iso(), self.session_id, trial.device, trial.expected, False, None, None, "",
            "FAIL", "WAKE_MISSED", 0.0, snap.wake_rate, snap.post_wake_accuracy, snap.end_to_end_accuracy)
        self.trial_log.log(result)
        self._post(TrialNotice(f"Trial {snap.total_trials}: FAIL \u2014 wake word not detected.", Tone.RED, result))

    def _void_trial(self, reason: str) -> None:
        trial, self._trial = self._trial, None
        if trial is None:
            return
        snap = self.metrics.snapshot()
        result = TrialResult(0, now_iso(), self.session_id, trial.device, trial.expected, trial.wake_detected,
                             trial.wake_word, None, "", "VOID", "", 0.0, snap.wake_rate, snap.post_wake_accuracy,
                             snap.end_to_end_accuracy, reason)
        self.trial_log.log(result)
        self._post(TrialNotice(f"Trial voided: {reason}.", Tone.YELLOW, result))

    def arm_trial(self, expected: Intent) -> Optional[str]:
        """Start one test trial. Returns None on success, else a user-facing reason it cannot start."""
        with self._lock:
            engine = self._engine
            if self._mode != Mode.TEST:
                return "Switch to Test mode first."
            if engine is None:
                return "Speech model is not ready."
            if self.capture.status != MicStatus.CONNECTED:
                return "Microphone is not connected."
            if self._trial is not None:
                return "A trial is already armed."
            if engine.state != ListeningState.IDLE_LISTENING:
                return "Wait for the current interaction to finish."
            now = self._mono()
            self._trial = _Trial(expected, now + engine.cooldown_remaining_s, self.capture.device_name)
            return None

    def cancel_trial(self) -> bool:
        with self._lock:
            if self._trial is None:
                return False
            self._void_trial("Cancelled by the evaluator")
            return True

    def trial_status(self) -> Optional[TrialStatus]:
        with self._lock:
            t = self._trial
            if t is None:
                return None
            now = self._mono()
            window = self._cfg.settings.evaluation.trial_wake_window_s
            return TrialStatus(
                t.expected, t.wake_detected, max(0.0, t.window_start - now),
                0.0 if t.wake_detected else max(0.0, t.window_start + window - now),
            )

    def new_test_session(self) -> None:
        """Reset the metrics and start a NEW CSV file (never reusing or appending to an old one)."""
        with self._lock:
            if self._trial is not None:
                self._void_trial("New session started")
            self.metrics.reset()
            base = session_id = new_session_id()
            n = 2
            while session_id == self.session_id or (self._logs_dir / f"test_trials_{session_id}.csv").exists():
                session_id = f"{base}_{n}"
                n += 1
            self.session_id = session_id
            self.trial_log = TrialCsvLogger(self._logs_dir, session_id)

    def metrics_snapshot(self) -> MetricsSnapshot:
        with self._lock:
            return self.metrics.snapshot()

    #=============================================================== false wakes
    def _record_false_wake(self, word: str, source: str, now: float) -> None:
        run = self._run
        self._false_total += 1
        if run is not None:
            run.count += 1
        self.false_wake_log.append({
            "timestamp": now_iso(),
            "session_id": run.session_id if run else self.session_id,
            "source": source,
            "condition": run.condition if run else "manual flag",
            "wake_word": word,
            "run_elapsed_s": f"{now - run.started:.1f}" if run else "",
            "microphone_device": self.capture.device_name,
        })
        self._post(self.false_wake_snapshot())

    def false_wake_snapshot(self) -> FalseWakeUpdate:
        with self._lock:
            run = self._run
            if run is None:
                return FalseWakeUpdate(self._false_total, False, 0, 0.0, None)
            elapsed = self._mono() - run.started
            return FalseWakeUpdate(self._false_total, True, run.count, elapsed,
                                   false_wakes_per_hour(run.count, elapsed))

    def start_false_wake_run(self, condition: str) -> Optional[str]:
        with self._lock:
            if self._mode != Mode.FALSE_WAKE:
                return "Switch to the False-wake test mode first."
            if self._engine is None:
                return "Speech model is not ready."
            if self.capture.status != MicStatus.CONNECTED:
                return "Microphone is not connected."
            if self._run is not None:
                return "A run is already in progress."
            self._run = _Run(new_session_id(), condition, self._mono(), now_iso(), self.capture.device_name)
            self._post(self.false_wake_snapshot())
            return None

    def stop_false_wake_run(self) -> Optional[FalseWakeUpdate]:
        """End the run, write its summary row, and return the final numbers (None if no run)."""
        with self._lock:
            run = self._run
            if run is None:
                return None
            final = self.false_wake_snapshot()
            self._run = None
            self.false_run_log.append({
                "session_id": run.session_id, "condition": run.condition, "started": run.started_iso,
                "ended": now_iso(), "duration_s": f"{final.run_elapsed_s:.1f}",
                "false_wake_events": run.count,
                "false_wakes_per_hour": "" if final.per_hour is None else f"{final.per_hour:.2f}",
                "microphone_device": run.device,
            })
            self._post(self.false_wake_snapshot())
            return final

    def flag_last_wake_false(self) -> Optional[str]:
        """Evaluator marks the most recent wake event as not deliberate (a false wake)."""
        with self._lock:
            last = self._last_wake
            if last is None:
                return "No wake event to flag yet."
            if last.flagged:
                return "That wake event is already counted as false."
            last.flagged = True
            self._record_false_wake(last.word, "manual_flag", self._mono())
            return None

    #======================================================================== mode / misc
    def set_mode(self, mode: Mode) -> None:
        with self._lock:
            if mode == self._mode:
                return
            if self._trial is not None:
                self._void_trial("Mode changed")
            if self._mode == Mode.FALSE_WAKE:
                self.stop_false_wake_run()
            self._mode = mode
            if self._engine is not None and self._engine.state != ListeningState.IDLE_LISTENING:
                self._engine_reset_requested = "Operating mode changed"

    def reset_state(self) -> StateSnapshot:
        with self._lock:
            return self._processor.reset()

    def listening_snapshot(self) -> ListeningSnapshot:
        engine = self._engine
        if engine is None:
            return ListeningSnapshot(ListeningState.IDLE_LISTENING, "", 0.0, 0.0, False, self.capture.status)
        return ListeningSnapshot(engine.state, engine.wake_word, engine.command_remaining_s,
                                 engine.cooldown_remaining_s, True, self.capture.status)
