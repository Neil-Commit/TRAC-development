"""Transcript text -> Intent"""

from __future__ import annotations
from typing import Dict, Optional, Sequence, Tuple
from .config_loader import CommandSet, normalize_phrase
from .event_models import Intent

UNKNOWN_MARKER = "[unk]"


def command_words(text: str) -> Tuple[str, ...]:
    return tuple(tok for tok in (text or "").split() if tok != UNKNOWN_MARKER)


def clean_command_transcript(text: str) -> str:
    tokens = (text or "").split()
    while tokens and tokens[0] == UNKNOWN_MARKER:
        tokens.pop(0)
    while tokens and tokens[-1] == UNKNOWN_MARKER:
        tokens.pop()
    return " ".join(tokens)


def split_wake_phrase(text: str, wake_words: Sequence[str]) -> Tuple[Optional[str], str]:
    norm = normalize_phrase(text)
    first, _, rest = norm.partition(" ")
    if first in wake_words:
        return first, rest
    return None, norm


class IntentMapper:
    def __init__(self, commands: CommandSet):
        self._lookup: Dict[str, Intent] = {
            phrase: spec.intent for spec in commands.commands for phrase in spec.accepted_phrases
        }

    def map(self, transcript: Optional[str]) -> Optional[Intent]:
        return self._lookup.get(normalize_phrase(clean_command_transcript(transcript or "")))
