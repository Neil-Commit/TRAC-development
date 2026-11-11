"""Shared vocabularyriries
Phase 1.1 only displays and logs these events
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Mapping, Optional

SOURCE_VOICE = "voice"
CONTRACT_FIELDS = ("source", "wake_word", "intent", "valid", "timestamp", "simulated_action")
_WAKE_WORD_RE = re.compile(r"^[a-z0-9]+$")


class Intent(str, Enum):
    FOLLOW_REQUEST = "FOLLOW_REQUEST"
    SAFE_STOP_REQUEST = "SAFE_STOP_REQUEST"
    SELECT_ENGINE_TOOLS = "SELECT_ENGINE_TOOLS"
    SELECT_CHASSIS_TOOLS = "SELECT_CHASSIS_TOOLS"
    SELECT_ELECTRICAL_TOOLS = "SELECT_ELECTRICAL_TOOLS"
    QUERY_TOOL_STATUS = "QUERY_TOOL_STATUS"
    CANCEL_PENDING_ACTION = "CANCEL_PENDING_ACTION"


class SystemState(str, Enum):
    """Simulated robot state."""

    STANDBY = "STANDBY"
    FOLLOW_REQUESTED = "FOLLOW_REQUESTED"
    PAUSED = "PAUSED"
    ACCESS_PENDING = "ACCESS_PENDING"


class ListeningState(str, Enum):
    """Wake-word flow: IDLE_LISTENING -> WAKE_DETECTED -> COMMAND_LISTENING ->
    COMMAND_ACCEPTED | COMMAND_REJECTED | COMMAND_TIMEOUT -> IDLE_LISTENING."""

    IDLE_LISTENING = "IDLE_LISTENING"
    WAKE_DETECTED = "WAKE_DETECTED"
    COMMAND_LISTENING = "COMMAND_LISTENING"
    COMMAND_ACCEPTED = "COMMAND_ACCEPTED"
    COMMAND_REJECTED = "COMMAND_REJECTED"
    COMMAND_TIMEOUT = "COMMAND_TIMEOUT"


class CommandKind(str, Enum):
    """How a command-listening window ended."""

    ACCEPTED = "COMMAND_ACCEPTED"
    REJECTED = "COMMAND_REJECTED"
    TIMEOUT = "COMMAND_TIMEOUT"


class Tone(str, Enum):
    """Semantic colour used by the dashboard (kept free of any GUI code)."""

    BLUE = "blue"      #=======listening for the wake word
    YELLOW = "yellow"  #=======wake word detected
    GREEN = "green"    #=======valid command accepted
    RED = "red"        #=======stop request, invalid command, or timeout
    GRAY = "gray"      #=======standby, cooldown, or microphone unavailable


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class CommandEvent:
    wake_word: str
    intent: Optional[Intent]
    valid: bool
    timestamp: str
    simulated_action: Optional[SystemState]
    source: str = SOURCE_VOICE

    def __post_init__(self) -> None:
        if not isinstance(self.wake_word, str) or not _WAKE_WORD_RE.match(self.wake_word):
            raise ValueError("wake_word must be a non-empty lower-case word")
        if self.valid and (self.intent is None or self.simulated_action is None):
            raise ValueError("A valid event needs an intent and a simulated_action")
        if not self.valid and (self.intent is not None or self.simulated_action is not None):
            raise ValueError("A rejected event must have intent=None and simulated_action=None")
        datetime.fromisoformat(self.timestamp) 

    @classmethod
    def accepted(cls, wake_word: str, intent: Intent, resulting_state: SystemState,
                 timestamp: Optional[str] = None) -> "CommandEvent":
        return cls(wake_word, intent, True, timestamp or now_iso(), resulting_state)

    @classmethod
    def rejected(cls, wake_word: str, timestamp: Optional[str] = None) -> "CommandEvent":
        return cls(wake_word, None, False, timestamp or now_iso(), None)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "wake_word": self.wake_word,
            "intent": self.intent.value if self.intent else None,
            "valid": self.valid,
            "timestamp": self.timestamp,
            "simulated_action": self.simulated_action.value if self.simulated_action else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CommandEvent":
        """Parse and validate an event produced by another module. Raises ValueError."""
        if set(data) != set(CONTRACT_FIELDS):
            raise ValueError(f"Event fields must be exactly {CONTRACT_FIELDS}, got {sorted(data)}")
        if data["source"] != SOURCE_VOICE:
            raise ValueError(f"Unsupported event source: {data['source']!r}")
        if not isinstance(data["valid"], bool):
            raise ValueError("'valid' must be a boolean")
        intent = Intent(data["intent"]) if data["intent"] is not None else None
        action = SystemState(data["simulated_action"]) if data["simulated_action"] is not None else None
        return cls(data["wake_word"], intent, data["valid"], data["timestamp"], action, data["source"])


def tone_for_state(state: SystemState) -> Tone:
    if state == SystemState.STANDBY:
        return Tone.GRAY
    if state == SystemState.PAUSED:
        return Tone.RED
    return Tone.YELLOW  # 


def tone_for_event(event: CommandEvent) -> Tone:
    if not event.valid or event.intent == Intent.SAFE_STOP_REQUEST:
        return Tone.RED
    return Tone.GREEN


def tone_for_listening(state: ListeningState, intent: Optional[Intent] = None) -> Tone:
    if state == ListeningState.IDLE_LISTENING:
        return Tone.BLUE
    if state in (ListeningState.WAKE_DETECTED, ListeningState.COMMAND_LISTENING):
        return Tone.YELLOW
    if state == ListeningState.COMMAND_ACCEPTED:
        return Tone.RED if intent == Intent.SAFE_STOP_REQUEST else Tone.GREEN
    return Tone.RED 
