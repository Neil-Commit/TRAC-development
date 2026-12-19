"""Presentation rules"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from .audio_input import MicStatus
from .event_models import Intent, ListeningState, Tone, tone_for_listening

OPEN_QUOTE, CLOSE_QUOTE = "\u201c", "\u201d"


def wake_label(word: str) -> str:
    return "TRAC" if word == "trac" else word.capitalize()


@dataclass(frozen=True)
class ListeningView:
    text: str
    tone: Tone


@dataclass(frozen=True)
class HeldResult:

    state: ListeningState          
    intent: Optional[Intent]
    detail: str


def listening_view(*, model_ready: bool, mic_status: MicStatus, state: ListeningState, wake_word: str,
                   command_remaining_s: float, cooldown_remaining_s: float,
                   held: Optional[HeldResult] = None) -> ListeningView:
    if not model_ready:
        return ListeningView("NOT LISTENING \u2014 speech model not ready", Tone.GRAY)
    if mic_status != MicStatus.CONNECTED:
        return ListeningView("NOT LISTENING \u2014 microphone unavailable", Tone.GRAY)
    if held is not None:
        return ListeningView(f"{held.state.value} \u2014 {held.detail}", tone_for_listening(held.state, held.intent))
    if state in (ListeningState.WAKE_DETECTED, ListeningState.COMMAND_LISTENING):
        return ListeningView(
            f"WAKE WORD DETECTED ({OPEN_QUOTE}{wake_label(wake_word)}{CLOSE_QUOTE}) \u2014 trigger say: your command\u2026 "
            f"{command_remaining_s:.1f} s", Tone.YELLOW)
    if cooldown_remaining_s > 0:
        return ListeningView(f"TRAC is listening \u2014 cooldown {cooldown_remaining_s:.1f} s", Tone.GRAY)
    return ListeningView(
        f"{ListeningState.IDLE_LISTENING.value} \u2014 Say {OPEN_QUOTE}TRAC{CLOSE_QUOTE} or {OPEN_QUOTE}Track{CLOSE_QUOTE}", Tone.BLUE)
