"""Wake-word flow as a pure state machine driven by audio (no threads, no GUI, no hardware).
    IDLE_LISTENING -> WAKE_DETECTED -> COMMAND_LISTENING ->
        COMMAND_ACCEPTED | COMMAND_REJECTED | COMMAND_TIMEOUT -> IDLE_LISTENING (after a cooldown)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Union

from .config_loader import Settings
from .event_models import CommandKind, Intent, ListeningState
from .intent_mapper import clean_command_transcript, command_words
from .recognizer import CommandRecognizer, WakeRecognizer

_EPS = 1e-6   

_STATE_FOR_KIND = {
    CommandKind.ACCEPTED: ListeningState.COMMAND_ACCEPTED,
    CommandKind.REJECTED: ListeningState.COMMAND_REJECTED,
    CommandKind.TIMEOUT: ListeningState.COMMAND_TIMEOUT,
}


@dataclass(frozen=True)
class EngineConfig:
    sample_rate: int = 16000
    preroll_ms: int = 500
    command_timeout_s: float = 4.0
    debounce_ms: int = 800
    cooldown_ms: int = 1500
    keep_command_audio: bool = False     

    @classmethod
    def from_settings(cls, settings: Settings) -> "EngineConfig":
        return cls(settings.audio.sample_rate, settings.wake.preroll_ms, settings.command.timeout_s,
                   settings.wake.debounce_ms, settings.wake.cooldown_ms, settings.logging.save_debug_audio)


#============================================================================== events
@dataclass(frozen=True)
class StateChanged:
    state: ListeningState
    audio_time: float


@dataclass(frozen=True)
class WakeDetected:
    word: str
    audio_time: float


@dataclass(frozen=True)
class CommandFinished:
    kind: CommandKind
    wake_word: str
    raw_transcript: str
    intent: Optional[Intent]
    audio_time: float
    audio: Optional[bytes] = None


EngineEvent = Union[StateChanged, WakeDetected, CommandFinished]


#============================================================================== helpers
class PreRollBuffer:
    """Keeps the most recent ``max_bytes`` of audio (whole 16-bit samples)."""

    def __init__(self, max_bytes: int):
        self._max = max_bytes - max_bytes % 2
        self._chunks: Deque[bytes] = deque()
        self._size = 0

    def append(self, pcm: bytes) -> None:
        if self._max <= 0:
            return
        self._chunks.append(pcm)
        self._size += len(pcm)
        while self._size > self._max:
            excess = self._size - self._max
            first = self._chunks[0]
            if len(first) <= excess:
                self._chunks.popleft()
                self._size -= len(first)
            else:
                cut = excess + (excess % 2)       
                self._chunks[0] = first[cut:]
                self._size -= cut

    def get(self) -> bytes:
        return b"".join(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()
        self._size = 0


class WakeGate:
    def __init__(self, debounce_s: float, cooldown_s: float):
        self._debounce = debounce_s
        self._cooldown = cooldown_s
        self.reset()

    def reset(self) -> None:
        self._last_wake: Optional[float] = None
        self._cooldown_until = 0.0

    def in_cooldown(self, now: float) -> bool:
        return now < self._cooldown_until - _EPS

    def cooldown_remaining(self, now: float) -> float:
        remaining = self._cooldown_until - now
        return remaining if remaining > _EPS else 0.0

    def start_cooldown(self, now: float) -> None:
        self._cooldown_until = now + self._cooldown

    def accept_wake(self, now: float) -> bool:
        if self.in_cooldown(now):
            return False
        if self._last_wake is not None and now - self._last_wake < self._debounce - _EPS:
            return False
        self._last_wake = now
        return True


#============================================================================== engine
class ListeningEngine:
    def __init__(self, config: EngineConfig, wake: WakeRecognizer, command: CommandRecognizer,
                 classify: Callable[[str], Optional[Intent]]):
        self._cfg = config
        self._wake = wake
        self._cmd = command
        self._classify = classify
        self._bytes_per_second = config.sample_rate * 2
        self._ring = PreRollBuffer(int(self._bytes_per_second * config.preroll_ms / 1000))
        self._gate = WakeGate(config.debounce_ms / 1000.0, config.cooldown_ms / 1000.0)
        self.command_stage_enabled = True
        self.reset()

    #============================================================================== state
    def reset(self) -> None:
        """Back to IDLE_LISTENING with a clean slate (e.g. after the microphone changed)."""
        self.state = ListeningState.IDLE_LISTENING
        self._samples = 0                
        self._t = 0.0
        self._deadline = 0.0
        self._wake_word = ""
        self._wake_stale = True        
        self._command_audio: Optional[bytearray] = None
        self._ring.clear()
        self._gate.reset()

    @property
    def audio_time(self) -> float:
        return self._t

    @property
    def wake_word(self) -> str:
        return self._wake_word

    @property
    def command_remaining_s(self) -> float:
        return max(0.0, self._deadline - self._t) if self.state == ListeningState.COMMAND_LISTENING else 0.0

    @property
    def cooldown_remaining_s(self) -> float:
        return self._gate.cooldown_remaining(self._t)

    #============================================================================== audio
    def process_audio(self, pcm: bytes) -> List[EngineEvent]:
        events: List[EngineEvent] = []
        if not pcm:
            return events
        self._ring.append(pcm)
        self._samples += len(pcm) // 2
        self._t = self._samples / self._cfg.sample_rate

        if self.state == ListeningState.IDLE_LISTENING:
            if self._gate.in_cooldown(self._t):
                self._wake_stale = True        
                return events
            if self._wake_stale:
                self._wake.reset()
                self._wake_stale = False
            word = self._wake.feed(pcm)
            if word and self._gate.accept_wake(self._t):
                self._begin_wake(word, events)
        elif self.state == ListeningState.COMMAND_LISTENING:
            self._command_step(pcm, events)
        return events

    #============================================================================== wake stage
    def _set(self, state: ListeningState, events: List[EngineEvent]) -> None:
        self.state = state
        events.append(StateChanged(state, self._t))

    def _begin_wake(self, word: str, events: List[EngineEvent]) -> None:
        self._wake_word = word
        events.append(WakeDetected(word, self._t))
        self._set(ListeningState.WAKE_DETECTED, events)
        if not self.command_stage_enabled:    
            self._gate.start_cooldown(self._t)
            self._wake_stale = True
            self._set(ListeningState.IDLE_LISTENING, events)
            return
        self._set(ListeningState.COMMAND_LISTENING, events)
        self._cmd.start()
        self._deadline = self._t + self._cfg.command_timeout_s
        preroll = self._ring.get()
        self._command_audio = bytearray(preroll) if self._cfg.keep_command_audio else None
        text = self._feed_command(preroll)
        if text is not None:
            self._finish_text(text, events)

    #============================================================================== command stage
    def _feed_command(self, pcm: bytes) -> Optional[str]:
        text = self._cmd.feed(pcm) if pcm else None
        if text is not None and command_words(text):
            return text
        return None

    def _command_step(self, pcm: bytes, events: List[EngineEvent]) -> None:
        if self._command_audio is not None:
            self._command_audio += pcm
        text = self._feed_command(pcm)
        if text is not None:
            self._finish_text(text, events)
        elif self._t >= self._deadline - _EPS:
            flushed = self._cmd.flush()      
            if command_words(flushed):
                self._finish_text(flushed, events)
            else:
                self._finish(CommandKind.TIMEOUT, "", None, events)

    def _finish_text(self, raw: str, events: List[EngineEvent]) -> None:
        intent = self._classify(clean_command_transcript(raw))
        self._finish(CommandKind.ACCEPTED if intent else CommandKind.REJECTED, raw, intent, events)

    def _finish(self, kind: CommandKind, raw: str, intent: Optional[Intent], events: List[EngineEvent]) -> None:
        audio = bytes(self._command_audio) if self._command_audio is not None else None
        self._command_audio = None
        self._set(_STATE_FOR_KIND[kind], events)
        events.append(CommandFinished(kind, self._wake_word, raw, intent, self._t, audio))
        self._gate.start_cooldown(self._t)
        self._wake_stale = True
        self._set(ListeningState.IDLE_LISTENING, events)
