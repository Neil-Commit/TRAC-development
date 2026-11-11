"""Wake word + command outcome -> simulated state -> command event"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .config_loader import CommandSet, ToolStatus
from .event_models import CommandEvent, CommandKind, Intent, now_iso
from .intent_mapper import IntentMapper, clean_command_transcript, split_wake_phrase
from .state_manager import StateManager, StateSnapshot


@dataclass(frozen=True)
class ProcessedCommand:
    wake_word: str
    kind: CommandKind
    transcript: str                 
    raw_transcript: str             
    intent: Optional[Intent]        
    event: CommandEvent
    response_text: str
    snapshot: StateSnapshot         


class CommandProcessor:
    def __init__(self, commands: CommandSet, tool_status: ToolStatus,
                 clock: Callable[[], str] = now_iso):
        self._commands = commands
        self._mapper = IntentMapper(commands)
        self._state = StateManager(commands, tool_status)
        self._clock = clock

    @property
    def mapper(self) -> IntentMapper:
        return self._mapper

    @property
    def snapshot(self) -> StateSnapshot:
        return self._state.snapshot

    def reset(self) -> StateSnapshot:
        return self._state.reset()

    def accept(self, wake_word: str, intent: Intent, transcript: str, raw: Optional[str] = None) -> ProcessedCommand:
        transition = self._state.apply(intent)
        event = CommandEvent.accepted(wake_word, intent, transition.snapshot.state, self._clock())
        return ProcessedCommand(wake_word, CommandKind.ACCEPTED, transcript, raw if raw is not None else transcript,
                                intent, event, transition.response_text, transition.snapshot)

    def reject(self, wake_word: str, transcript: str, raw: Optional[str] = None) -> ProcessedCommand:
        """Unapproved phrase after a wake word: no state change and no valid event."""
        return ProcessedCommand(wake_word, CommandKind.REJECTED, transcript, raw if raw is not None else transcript,
                                None, CommandEvent.rejected(wake_word, self._clock()),
                                self._commands.not_recognized_message, self._state.snapshot)

    def timeout(self, wake_word: str) -> ProcessedCommand:
        """Wake word heard but no command before the timeout: no state change."""
        return ProcessedCommand(wake_word, CommandKind.TIMEOUT, "", "", None,
                                CommandEvent.rejected(wake_word, self._clock()),
                                self._commands.timeout_message, self._state.snapshot)

    def finish(self, wake_word: str, kind: CommandKind, raw_transcript: str,
               intent: Optional[Intent]) -> ProcessedCommand:
        """Apply the outcome the listening engine reported."""
        if kind == CommandKind.TIMEOUT:
            return self.timeout(wake_word)
        cleaned = clean_command_transcript(raw_transcript)
        if kind == CommandKind.ACCEPTED and intent is not None:
            return self.accept(wake_word, intent, cleaned, raw_transcript)
        return self.reject(wake_word, cleaned, raw_transcript)

    def process_text(self, text: str, wake_words) -> ProcessedCommand:
        wake, rest = split_wake_phrase(text, tuple(wake_words))
        if wake is None:
            return self.reject(next(iter(wake_words)), rest)
        intent = self._mapper.map(rest)
        if intent is None:
            return self.reject(wake, rest)
        return self.accept(wake, intent, rest)
