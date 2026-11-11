"""CSV evaluation logs and the optional debug-audio writer."""
#==============================================================================
# this not mine also~ so if shit fucked up ai will look into this
#==============================================================================
from __future__ import annotations

import csv
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .event_models import Intent

EVENT_COLUMNS = ["timestamp", "mode", "source", "wake_word", "intent", "valid", "simulated_action",
                 "outcome", "transcript", "raw_transcript", "response_time_ms", "microphone_device"]
TRIAL_COLUMNS = ["trial_number", "timestamp", "session_id", "microphone_device", "expected_intent",
                 "wake_detected", "wake_word", "recognized_intent", "transcript", "result", "failure_reason",
                 "response_time_ms", "wake_detection_rate_percent", "post_wake_command_accuracy_percent",
                 "end_to_end_accuracy_percent", "void_reason"]
FALSE_WAKE_COLUMNS = ["timestamp", "session_id", "source", "condition", "wake_word", "run_elapsed_s",
                      "microphone_device"]
FALSE_WAKE_RUN_COLUMNS = ["session_id", "condition", "started", "ended", "duration_s", "false_wake_events",
                          "false_wakes_per_hour", "microphone_device"]


def new_session_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_cell(value: object) -> object:
    """Stop spreadsheet apps from treating text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def _pct(value: Optional[float]) -> str:
    return "" if value is None else f"{value:.1f}"


class CsvLog:
    """Append-only CSV with a header. Failures (e.g. file open in Excel) never raise: the error is kept in
    ``last_error`` so the UI can show it and the app keeps working."""

    def __init__(self, path: Path, columns: List[str]):
        self.path = Path(path)
        self._columns = columns
        self.last_error: Optional[str] = None

    def append(self, row: Dict[str, object]) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            is_new = not self.path.exists() or self.path.stat().st_size == 0
            with open(self.path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._columns, extrasaction="ignore")
                if is_new:
                    writer.writeheader()
                writer.writerow({k: _safe_cell(v) for k, v in row.items()})
            self.last_error = None
            return True
        except OSError as exc:
            self.last_error = f"Could not write {self.path.name}: {exc}"
            return False


class EventCsvLogger(CsvLog):
    """logs/command_events.csv: every interaction that followed a wake word, in both modes."""

    def __init__(self, logs_dir: Path):
        super().__init__(Path(logs_dir) / "command_events.csv", EVENT_COLUMNS)

    def log(self, event_dict: Dict[str, object], mode: str, outcome: str, transcript: str, raw_transcript: str,
            response_time_ms: float, microphone_device: str) -> bool:
        return self.append({**event_dict, "mode": mode, "outcome": outcome, "transcript": transcript,
                            "raw_transcript": raw_transcript, "response_time_ms": f"{response_time_ms:.0f}",
                            "microphone_device": microphone_device})


@dataclass(frozen=True)
class TrialResult:
    trial_number: int                       # 0 for void trials
    timestamp: str
    session_id: str
    microphone_device: str
    expected_intent: Intent
    wake_detected: bool
    wake_word: Optional[str]
    recognized_intent: Optional[Intent]
    transcript: str
    result: str                             # "PASS", "FAIL" or "VOID"
    failure_reason: str                     # WAKE_MISSED / COMMAND_TIMEOUT / COMMAND_REJECTED / WRONG_INTENT
    response_time_ms: float
    wake_rate: Optional[float]              # running metrics AFTER this trial
    post_wake_accuracy: Optional[float]
    end_to_end_accuracy: Optional[float]
    void_reason: str = ""

    @property
    def counted(self) -> bool:
        return self.result != "VOID"


class TrialCsvLogger(CsvLog):
    """logs/test_trials_<session_id>.csv: one file per evaluation session."""

    def __init__(self, logs_dir: Path, session_id: str):
        super().__init__(Path(logs_dir) / f"test_trials_{session_id}.csv", TRIAL_COLUMNS)
        self.session_id = session_id

    def log(self, t: TrialResult) -> bool:
        return self.append({
            "trial_number": t.trial_number or "", "timestamp": t.timestamp, "session_id": t.session_id,
            "microphone_device": t.microphone_device, "expected_intent": t.expected_intent.value,
            "wake_detected": "yes" if t.wake_detected else "no", "wake_word": t.wake_word or "",
            "recognized_intent": t.recognized_intent.value if t.recognized_intent else "",
            "transcript": t.transcript, "result": t.result, "failure_reason": t.failure_reason,
            "response_time_ms": f"{t.response_time_ms:.0f}" if t.counted and t.wake_detected else "",
            "wake_detection_rate_percent": _pct(t.wake_rate),
            "post_wake_command_accuracy_percent": _pct(t.post_wake_accuracy),
            "end_to_end_accuracy_percent": _pct(t.end_to_end_accuracy), "void_reason": t.void_reason,
        })


class FalseWakeEventLogger(CsvLog):
    """logs/false_wake_events.csv: wake events with no deliberate wake phrase (kept apart from trials)."""

    def __init__(self, logs_dir: Path):
        super().__init__(Path(logs_dir) / "false_wake_events.csv", FALSE_WAKE_COLUMNS)


class FalseWakeRunLogger(CsvLog):
    """logs/false_wake_runs.csv: one summary row per finished false-wake run."""

    def __init__(self, logs_dir: Path):
        super().__init__(Path(logs_dir) / "false_wake_runs.csv", FALSE_WAKE_RUN_COLUMNS)


def write_debug_wav(path: Path, pcm: bytes, sample_rate: int = 16000) -> Path:
    """Write 16-bit mono PCM to a WAV file. Only used when logging.save_debug_audio is true."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return path
