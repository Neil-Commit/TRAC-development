import csv
import wave

import pytest

from src.event_models import Intent
from src.test_logger import (EventCsvLogger, FalseWakeEventLogger, FalseWakeRunLogger, TrialCsvLogger, TrialResult,
                             write_debug_wav)

TS = "2026-11-08T14:00:00.000+08:00"


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def trial(result="PASS", wake=True, recognized=Intent.FOLLOW_REQUEST, reason="", device="=Evil Mic", n=1):
    return TrialResult(n, TS, "S1", device, Intent.FOLLOW_REQUEST, wake, "trac" if wake else None, recognized,
                       "follow" if recognized else "", result, reason, 1234.5, 75.0, 66.7, 50.0)


def test_trial_csv_records_everything_the_evaluation_needs(tmp_path):
    log = TrialCsvLogger(tmp_path, "S1")
    assert log.log(trial()) and log.log(trial("FAIL", False, None, "WAKE_MISSED", "USB Mic", 2))
    a, b = read(log.path)
    for col in ("expected_intent", "wake_detected", "recognized_intent", "result", "timestamp", "response_time_ms",
                "microphone_device", "wake_detection_rate_percent", "post_wake_command_accuracy_percent",
                "end_to_end_accuracy_percent", "failure_reason"):
        assert col in a
    assert a["wake_detected"] == "yes" and a["result"] == "PASS" and a["response_time_ms"] == "1234"
    assert a["wake_detection_rate_percent"] == "75.0" and a["post_wake_command_accuracy_percent"] == "66.7"
    assert a["end_to_end_accuracy_percent"] == "50.0"
    assert a["microphone_device"] == "'=Evil Mic"                       # spreadsheet-formula guard
    assert b["wake_detected"] == "no" and b["recognized_intent"] == "" and b["failure_reason"] == "WAKE_MISSED"
    assert b["response_time_ms"] == ""                                 # no command, so no end-to-end time


def test_void_trials_are_logged_with_a_reason(tmp_path):
    log = TrialCsvLogger(tmp_path, "S1")
    void = TrialResult(0, TS, "S1", "Mic", Intent.FOLLOW_REQUEST, False, None, None, "", "VOID", "", 0.0,
                       None, None, None, "Cancelled by the evaluator")
    assert not void.counted
    log.log(void)
    row = read(log.path)[0]
    assert row["result"] == "VOID" and row["void_reason"] == "Cancelled by the evaluator" and row["trial_number"] == ""


def test_event_csv_has_wake_word_and_outcome(tmp_path):
    log = EventCsvLogger(tmp_path)
    log.log({"source": "voice", "wake_word": "track", "intent": None, "valid": False, "timestamp": TS,
             "simulated_action": None}, "use", "COMMAND_TIMEOUT", "", "", 4012.0, "Laptop Mic")
    row = read(log.path)[0]
    assert row["wake_word"] == "track" and row["outcome"] == "COMMAND_TIMEOUT" and row["valid"] == "False"
    assert row["response_time_ms"] == "4012" and row["source"] == "voice"


def test_false_wake_logs_are_separate_files(tmp_path):
    ev, runs = FalseWakeEventLogger(tmp_path), FalseWakeRunLogger(tmp_path)
    assert ev.path.name == "false_wake_events.csv" and runs.path.name == "false_wake_runs.csv"
    ev.append({"timestamp": TS, "session_id": "R1", "source": "auto_run", "condition": "silence", "wake_word": "track",
               "run_elapsed_s": "12.5", "microphone_device": "Mic"})
    runs.append({"session_id": "R1", "condition": "silence", "started": TS, "ended": TS, "duration_s": "60.0",
                 "false_wake_events": 1, "false_wakes_per_hour": "60.00", "microphone_device": "Mic"})
    assert read(ev.path)[0]["condition"] == "silence" and read(runs.path)[0]["false_wakes_per_hour"] == "60.00"


def test_csv_failure_is_reported_not_raised(tmp_path):
    blocker = tmp_path / "logs"
    blocker.write_text("a file where a folder should be")
    log = EventCsvLogger(blocker)
    assert log.append({"timestamp": "x"}) is False and "Could not write" in log.last_error


def test_debug_wav_is_a_valid_16khz_mono_file(tmp_path):
    path = write_debug_wav(tmp_path / "d" / "x.wav", b"\x01\x00" * 1600)
    with wave.open(str(path)) as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()) == (1, 2, 16000, 1600)
