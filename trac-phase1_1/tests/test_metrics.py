import pytest

from src.metrics import (TrialMetrics, end_to_end_voice_command_accuracy, false_wakes_per_hour,
                         post_wake_command_accuracy, wake_word_detection_rate)


def test_formulas_match_the_specification():
    assert wake_word_detection_rate(9, 10) == 90.0
    assert post_wake_command_accuracy(8, 9) == pytest.approx(88.888, rel=1e-3)
    assert end_to_end_voice_command_accuracy(8, 10) == 80.0
    assert end_to_end_voice_command_accuracy(10, 10) == 100.0 and end_to_end_voice_command_accuracy(0, 5) == 0.0


@pytest.mark.parametrize("fn", [wake_word_detection_rate, post_wake_command_accuracy, end_to_end_voice_command_accuracy])
def test_no_denominator_means_no_value(fn):
    assert fn(0, 0) is None


def test_false_wakes_per_hour():
    assert false_wakes_per_hour(3, 1800) == 6.0
    assert false_wakes_per_hour(0, 3600) == 0.0
    assert false_wakes_per_hour(2, 0) is None


def test_tracker_separates_the_three_metrics():
    m = TrialMetrics()
    for wake, ok in [(True, True)] * 7 + [(True, False), (True, False), (False, False)]:
        m.record(wake, ok)
    s = m.snapshot()
    assert (s.total_trials, s.wake_detections, s.correct_intents) == (10, 9, 7)
    assert s.wake_rate == 90.0
    assert s.post_wake_accuracy == pytest.approx(7 / 9 * 100)
    assert s.end_to_end_accuracy == 70.0                    # the Phase 1.1 criterion: wake AND intent correct


def test_end_to_end_equals_wake_rate_times_post_wake_accuracy():
    m = TrialMetrics()
    for wake, ok in [(True, True), (True, True), (True, False), (False, False)]:
        m.record(wake, ok)
    s = m.snapshot()
    assert s.end_to_end_accuracy == pytest.approx(s.wake_rate * s.post_wake_accuracy / 100)


def test_ninety_percent_criterion_boundary():
    m = TrialMetrics()
    for _ in range(9):
        m.record(True, True)
    m.record(False, False)
    assert m.snapshot().end_to_end_accuracy == 90.0


def test_a_correct_intent_without_a_wake_detection_is_impossible():
    with pytest.raises(ValueError):
        TrialMetrics().record(False, True)


def test_empty_and_reset():
    m = TrialMetrics()
    assert m.snapshot().wake_rate is None and m.snapshot().end_to_end_accuracy is None
    m.record(True, True)
    m.reset()
    assert m.snapshot().total_trials == 0
