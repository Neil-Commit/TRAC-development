"""Controller with a fake microphone and scripted recognizers (real worker thread, fake wall clock)."""

import dataclasses
import queue
import time
import wave

import pytest

from src.audio_input import AudioCapture, list_input_devices
from src.command_processor import CommandProcessor
from src.controller import (CommandOutcome, FalseWakeUpdate, Mode, ModelStatus, Notice, TrialNotice, VoiceController,
                            WakeEvent)
from src.event_models import CommandKind, Intent, ListeningState, SystemState
from src.recognizer import RecognizerError
from fakes import FakeSD, chunk, say_chunk, silence, wake_chunk
from rig import Rig, next_update, rows, wait_until


@pytest.fixture
def rig(config, tmp_path):
    r = Rig(config, tmp_path).start()
    yield r
    r.controller.shutdown()


# --------------------------------------------------------------------------- use mode
def test_startup_discards_buffered_audio_before_signalling_ready(config, tmp_path, monkeypatch):
    r = Rig(config, tmp_path)
    clear = r.capture.clear_chunks
    ready_during_clear = []

    def observe_clear():
        ready_during_clear.append(r.controller.model_ready)
        clear()

    monkeypatch.setattr(r.capture, "clear_chunks", observe_clear)
    r.sd.last_stream.push(wake_chunk("trac"))
    try:
        r.start()
        assert ready_during_clear == [False]
        wake, outcome = r.speak("track", "stop")
        assert wake.word == "track" and outcome.processed.intent == Intent.SAFE_STOP_REQUEST
    finally:
        r.controller.shutdown()


def test_use_mode_wake_then_command_updates_state_and_logs(rig):
    wake_event, out = rig.speak("track", "engine tools", delay=1.2)
    assert wake_event.word == "track" and wake_event.mode == Mode.USE and not wake_event.scored
    assert out.processed.kind == CommandKind.ACCEPTED and out.processed.intent == Intent.SELECT_ENGINE_TOOLS
    assert out.processed.snapshot.state == SystemState.ACCESS_PENDING
    assert out.processed.event.wake_word == "track" and out.processed.event.valid
    assert out.response_time_ms == pytest.approx(1200.0) and out.trial is None
    assert out.microphone_device == "Built-in Mic"
    (row,) = rows(rig.tmp / "command_events.csv")
    assert row["wake_word"] == "track" and row["intent"] == "SELECT_ENGINE_TOOLS" and row["valid"] == "True"
    assert row["outcome"] == "COMMAND_ACCEPTED" and row["mode"] == "use" and row["response_time_ms"] == "1200"
    assert row["simulated_action"] == "ACCESS_PENDING"


def test_returns_to_wake_listening_after_the_interaction(rig):
    rig.speak("trac", "follow")
    assert rig.controller.listening_snapshot().state == ListeningState.IDLE_LISTENING
    assert rig.controller.listening_snapshot().cooldown_remaining_s > 0
    rig.idle(2.0)
    assert rig.controller.listening_snapshot().cooldown_remaining_s == 0
    _, out = rig.speak("trac", "stop")
    assert out.processed.snapshot.state == SystemState.PAUSED and not out.processed.snapshot.follow_requested


def test_rejected_command_is_logged_and_leaves_state_unchanged(rig):
    rig.speak("trac", "follow")
    rig.idle(2.0)
    _, out = rig.speak("trac", "open the doors")
    assert out.processed.kind == CommandKind.REJECTED and not out.processed.event.valid
    assert out.processed.response_text == "Command not recognized. Please try again."
    assert rig.controller.snapshot.state == SystemState.FOLLOW_REQUESTED
    last = rows(rig.tmp / "command_events.csv")[-1]
    assert last["outcome"] == "COMMAND_REJECTED" and last["valid"] == "False" and last["transcript"] == "open the doors"


def test_command_timeout_is_reported_logged_and_changes_nothing(rig):
    rig.push(wake_chunk("trac"))
    next_update(rig.controller, WakeEvent)
    snap = rig.controller.listening_snapshot()
    assert snap.state == ListeningState.COMMAND_LISTENING and snap.command_remaining_s > 3.5
    rig.clock.t += 4.0
    rig.idle(4.0)
    out = next_update(rig.controller, CommandOutcome)
    assert out.processed.kind == CommandKind.TIMEOUT and out.processed.intent is None and not out.processed.event.valid
    assert out.processed.response_text == "No command heard. Returning to wake-word listening."
    assert rig.controller.snapshot.state == SystemState.STANDBY
    assert rows(rig.tmp / "command_events.csv")[0]["outcome"] == "COMMAND_TIMEOUT"
    assert rig.controller.listening_snapshot().state == ListeningState.IDLE_LISTENING


# --------------------------------------------------------------------------- test mode
def trial_idle(rig):
    rig.idle(2.0)           # let the cooldown pass


def test_test_mode_trials_and_the_three_metrics(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    assert c.arm_trial(Intent.FOLLOW_REQUEST) is None
    assert c.trial_status().expected == Intent.FOLLOW_REQUEST and not c.trial_status().wake_detected

    ev, out = rig.speak("trac", "follow")                       # 1: PASS
    assert ev.scored and out.trial.result == "PASS" and out.trial.failure_reason == ""
    assert c.trial_status() is None                             # a trial is consumed by its interaction

    trial_idle(rig)
    c.arm_trial(Intent.SAFE_STOP_REQUEST)
    _, out = rig.speak("track", "follow")                       # 2: wake ok, WRONG intent
    assert out.trial.result == "FAIL" and out.trial.failure_reason == "WRONG_INTENT"
    assert out.trial.recognized_intent == Intent.FOLLOW_REQUEST

    trial_idle(rig)
    c.arm_trial(Intent.SAFE_STOP_REQUEST)
    rig.push(wake_chunk("trac"))                                # 3: wake ok, command timeout
    next_update(c, WakeEvent)
    rig.clock.t += 4
    rig.idle(4.0)
    out = next_update(c, CommandOutcome)
    assert out.trial.result == "FAIL" and out.trial.failure_reason == "COMMAND_TIMEOUT"

    trial_idle(rig)
    c.arm_trial(Intent.QUERY_TOOL_STATUS)
    rig.clock.t += 9                                            # 4: no wake word within the 8 s window
    note = next_update(c, TrialNotice)
    assert note.trial.failure_reason == "WAKE_MISSED" and not note.trial.wake_detected

    snap = c.metrics_snapshot()
    assert (snap.total_trials, snap.wake_detections, snap.correct_intents) == (4, 3, 1)
    assert snap.wake_rate == 75.0 and snap.end_to_end_accuracy == 25.0
    assert snap.post_wake_accuracy == pytest.approx(100 / 3)

    got = rows(c.trial_log.path)
    assert [r["result"] for r in got] == ["PASS", "FAIL", "FAIL", "FAIL"]
    assert [r["failure_reason"] for r in got] == ["", "WRONG_INTENT", "COMMAND_TIMEOUT", "WAKE_MISSED"]
    assert [r["wake_detected"] for r in got] == ["yes", "yes", "yes", "no"]
    assert got[0]["expected_intent"] == "FOLLOW_REQUEST" and got[0]["recognized_intent"] == "FOLLOW_REQUEST"
    assert got[0]["wake_word"] == "trac" and got[1]["wake_word"] == "track" and got[3]["wake_word"] == ""
    assert got[3]["recognized_intent"] == "" and got[3]["response_time_ms"] == ""
    assert got[-1]["wake_detection_rate_percent"] == "75.0" and got[-1]["end_to_end_accuracy_percent"] == "25.0"
    assert got[-1]["post_wake_command_accuracy_percent"] == "33.3"
    assert got[0]["microphone_device"] == "Built-in Mic" and got[0]["timestamp"] and got[0]["response_time_ms"]


def test_trial_window_does_not_start_until_cooldown_ends(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    rig.speak("trac", "follow")
    assert c.arm_trial(Intent.FOLLOW_REQUEST) is None            # armed during the cooldown
    status = c.trial_status()
    assert status.wait_s == pytest.approx(1.5, abs=0.01) and status.remaining_s > 8.0


def test_unarmed_test_mode_interactions_are_processed_but_not_scored(rig):
    rig.controller.set_mode(Mode.TEST)
    ev, out = rig.speak("trac", "follow")
    assert not ev.scored and out.trial is None and rig.controller.metrics_snapshot().total_trials == 0
    assert not rig.controller.trial_log.path.exists()


def test_cancelled_trial_is_void_and_not_counted(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    c.arm_trial(Intent.FOLLOW_REQUEST)
    assert c.cancel_trial() and not c.cancel_trial()
    note = next_update(c, TrialNotice)
    assert note.trial.result == "VOID" and "evaluator" in note.trial.void_reason
    assert c.metrics_snapshot().total_trials == 0
    assert rows(c.trial_log.path)[0]["result"] == "VOID"


def test_arm_trial_refusals(rig):
    c = rig.controller
    assert "Test mode" in c.arm_trial(Intent.FOLLOW_REQUEST)
    c.set_mode(Mode.TEST)
    assert c.arm_trial(Intent.FOLLOW_REQUEST) is None
    assert "already armed" in c.arm_trial(Intent.FOLLOW_REQUEST)
    c.cancel_trial()
    rig.push(wake_chunk())
    next_update(c, WakeEvent)
    assert "current interaction" in c.arm_trial(Intent.FOLLOW_REQUEST)


def test_arm_trial_requires_microphone_and_model(config, tmp_path):
    r = Rig(config, tmp_path)
    r.controller.set_mode(Mode.TEST)
    assert "not ready" in r.controller.arm_trial(Intent.FOLLOW_REQUEST)
    r.start()
    r.capture.close()
    assert "Microphone" in r.controller.arm_trial(Intent.FOLLOW_REQUEST)
    r.controller.shutdown()


def test_missed_wake_with_unplugged_microphone_is_void_not_a_miss(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    c.arm_trial(Intent.FOLLOW_REQUEST)
    # the microphone stays "open" but stops delivering audio:
    rig.capture._last_callback = time.monotonic() - 10
    rig.clock.t += 9
    note = next_update(c, TrialNotice)
    assert note.trial.result == "VOID" and "Microphone" in note.trial.void_reason
    assert c.metrics_snapshot().total_trials == 0


def test_mode_change_voids_the_armed_trial(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    c.arm_trial(Intent.FOLLOW_REQUEST)
    c.set_mode(Mode.USE)
    assert next_update(c, TrialNotice).trial.void_reason == "Mode changed" and c.trial_status() is None


def test_new_session_resets_metrics_and_starts_a_new_file(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    c.arm_trial(Intent.FOLLOW_REQUEST)
    rig.speak("trac", "follow")
    first = c.trial_log.path
    c.new_test_session()
    c.new_test_session()                                         # same second: still a distinct file
    assert c.metrics_snapshot().total_trials == 0 and c.trial_log.path != first
    assert len(list(rig.tmp.glob("test_trials_*.csv"))) == 1


def test_device_change_mid_interaction_resets_listening_and_voids_the_trial(rig):
    c = rig.controller
    c.set_mode(Mode.TEST)
    c.arm_trial(Intent.FOLLOW_REQUEST)
    rig.push(wake_chunk())
    next_update(c, WakeEvent)
    assert c.listening_snapshot().state == ListeningState.COMMAND_LISTENING
    rig.capture.open(list_input_devices(rig.sd)[1])              # user picks another microphone
    note = next_update(c, TrialNotice)
    assert note.trial.result == "VOID" and "Microphone changed" in note.trial.void_reason
    wait_until(lambda: c.listening_snapshot().state == ListeningState.IDLE_LISTENING)


# ---------------------------------------------------------------------------- false wakes
def test_false_wake_run_counts_wakes_without_touching_state(rig):
    c = rig.controller
    assert "False-wake" in c.start_false_wake_run("silence")
    c.set_mode(Mode.FALSE_WAKE)
    assert c.start_false_wake_run("ordinary conversation") is None
    assert "already" in c.start_false_wake_run("silence")

    rig.push(wake_chunk("track"))
    next_update(c, WakeEvent)
    rig.idle(2.0)
    rig.push(wake_chunk("trac"))
    next_update(c, WakeEvent)
    wait_until(lambda: c.false_wake_snapshot().run_count == 2)
    rig.clock.t += 1800.0                                        # half an hour passes
    snap = c.false_wake_snapshot()
    assert (snap.total, snap.run_active, snap.run_count) == (2, True, 2)
    assert snap.per_hour == pytest.approx(4.0, rel=0.01)

    final = c.stop_false_wake_run()
    assert final.run_count == 2 and c.stop_false_wake_run() is None
    events = rows(rig.tmp / "false_wake_events.csv")
    assert [(e["wake_word"], e["condition"], e["source"]) for e in events] == [
        ("track", "ordinary conversation", "auto_run"), ("trac", "ordinary conversation", "auto_run")]
    (summary,) = rows(rig.tmp / "false_wake_runs.csv")
    assert summary["false_wake_events"] == "2" and summary["false_wakes_per_hour"] == "4.00"
    assert summary["condition"] == "ordinary conversation"
    assert c.snapshot.state == SystemState.STANDBY               # no command stage, no state change
    assert not (rig.tmp / "command_events.csv").exists()
    assert rig.cmd.started == 0


def test_wake_in_false_wake_mode_without_a_run_is_not_counted(rig):
    rig.controller.set_mode(Mode.FALSE_WAKE)
    rig.push(wake_chunk())
    next_update(rig.controller, WakeEvent)
    assert rig.controller.false_wake_snapshot().total == 0 and not (rig.tmp / "false_wake_events.csv").exists()


def test_leaving_false_wake_mode_ends_the_run_and_writes_the_summary(rig):
    c = rig.controller
    c.set_mode(Mode.FALSE_WAKE)
    c.start_false_wake_run("recorded workshop noise")
    c.set_mode(Mode.USE)
    assert rows(rig.tmp / "false_wake_runs.csv")[0]["condition"] == "recorded workshop noise"
    assert not c.false_wake_snapshot().run_active


def test_evaluator_can_flag_a_wake_as_false_once(rig):
    c = rig.controller
    assert "No wake" in c.flag_last_wake_false()
    rig.speak("track", "follow")
    assert c.flag_last_wake_false() is None
    assert "already" in c.flag_last_wake_false()
    assert c.false_wake_snapshot().total == 1
    (row,) = rows(rig.tmp / "false_wake_events.csv")
    assert row["source"] == "manual_flag" and row["wake_word"] == "track"


# -------------------------------------------------------------------------- robustness
def test_model_failure_is_reported_with_its_message(config, tmp_path):
    cfg = dataclasses.replace(config, settings=dataclasses.replace(
        config.settings, logging=dataclasses.replace(config.settings.logging, directory=tmp_path)))

    def broken():
        raise RecognizerError("Vosk model not found at X. Download it.")

    c = VoiceController(cfg, CommandProcessor(cfg.commands, cfg.tool_status), AudioCapture(sd_module=FakeSD()), broken)
    c.start()
    status = next_update(c, ModelStatus)
    assert not status.ready and "Vosk model not found" in status.message and not c.model_ready
    c.shutdown()


def test_engine_crash_is_reported_and_listening_continues(rig):
    original = rig.wake.feed
    rig.wake.feed = lambda pcm: (_ for _ in ()).throw(RuntimeError("boom"))
    rig.sd.last_stream.push(silence())
    assert "Listening error" in next_update(rig.controller, Notice).message
    rig.wake.feed = original
    rig.pushed = 0
    rig.controller._engine.reset()
    _, out = rig.speak("trac", "follow")
    assert out.processed.intent == Intent.FOLLOW_REQUEST


def test_microphone_dying_mid_command_abandons_the_interaction(rig):
    rig.push(wake_chunk())
    next_update(rig.controller, WakeEvent)
    rig.capture._last_callback = time.monotonic() - 10
    assert "abandoned" in next_update(rig.controller, Notice).message
    wait_until(lambda: rig.controller.listening_snapshot().state == ListeningState.IDLE_LISTENING)


def test_reset_state_returns_the_simulation_to_standby(rig):
    rig.speak("trac", "stop")
    assert rig.controller.reset_state().state == SystemState.STANDBY


# --------------------------------------------------------------------------- debug audio
def test_raw_audio_is_not_saved_by_default(rig):
    rig.speak("trac", "stop")
    assert not (rig.tmp / "debug_audio").exists()
    assert not list(rig.tmp.rglob("*.wav"))


def test_debug_audio_is_written_only_when_enabled(config, tmp_path):
    r = Rig(config, tmp_path, save_debug_audio=True).start()
    r.push(silence(), silence())
    r.speak("trac", "stop")
    wait_until(lambda: list((tmp_path / "debug_audio").glob("*.wav")))
    (path,) = (tmp_path / "debug_audio").glob("*.wav")
    with wave.open(str(path)) as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 16000)
        assert wf.getnframes() >= 3200
    r.controller.shutdown()
