"""Evaluation metrics"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


def _percent(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator <= 0 else numerator / denominator * 100.0


def wake_word_detection_rate(successful_wake_detections: int, total_wake_attempts: int) -> Optional[float]:
    return _percent(successful_wake_detections, total_wake_attempts)


def post_wake_command_accuracy(correct_intents: int, total_commands_after_detected_wake: int) -> Optional[float]:
    return _percent(correct_intents, total_commands_after_detected_wake)


def end_to_end_voice_command_accuracy(correct_wake_and_intent: int, total_test_trials: int) -> Optional[float]:
    return _percent(correct_wake_and_intent, total_test_trials)


def false_wakes_per_hour(false_wake_count: int, elapsed_seconds: float) -> Optional[float]:
    return None if elapsed_seconds <= 0 else false_wake_count / (elapsed_seconds / 3600.0)


@dataclass(frozen=True)
class MetricsSnapshot:
    total_trials: int = 0
    wake_detections: int = 0
    correct_intents: int = 0

    @property
    def wake_rate(self) -> Optional[float]:
        return wake_word_detection_rate(self.wake_detections, self.total_trials)

    @property
    def post_wake_accuracy(self) -> Optional[float]:
        return post_wake_command_accuracy(self.correct_intents, self.wake_detections)

    @property
    def end_to_end_accuracy(self) -> Optional[float]:
        return end_to_end_voice_command_accuracy(self.correct_intents, self.total_trials)


class TrialMetrics:
    def __init__(self) -> None:
        self._total = 0
        self._wake = 0
        self._correct = 0

    def record(self, wake_detected: bool, intent_correct: bool) -> None:
        if intent_correct and not wake_detected:
            raise ValueError("A trial cannot have a correct intent without a detected wake word")
        self._total += 1
        self._wake += int(wake_detected)
        self._correct += int(intent_correct)

    def snapshot(self) -> MetricsSnapshot:
        return MetricsSnapshot(self._total, self._wake, self._correct)

    def reset(self) -> None:
        self._total = self._wake = self._correct = 0
