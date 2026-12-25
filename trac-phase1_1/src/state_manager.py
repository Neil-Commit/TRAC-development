"""Simulated robot state machine"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .config_loader import CommandSet, Compartment, ToolStatus
from .event_models import Intent, SystemState

_SELECT_INTENTS = {
    Intent.SELECT_ENGINE_TOOLS, Intent.SELECT_CHASSIS_TOOLS, Intent.SELECT_ELECTRICAL_TOOLS,
}


@dataclass(frozen=True)
class StateSnapshot:
    state: SystemState = SystemState.STANDBY
    selected_compartment: Optional[Compartment] = None
    follow_requested: bool = False
    stop_latched: bool = False


@dataclass(frozen=True)
class Transition:
    snapshot: StateSnapshot
    response_text: str


class StateManager:
    def __init__(self, commands: CommandSet, tool_status: ToolStatus):
        self._commands = commands
        self._tool_status = tool_status
        self._snapshot = StateSnapshot()

    @property
    def snapshot(self) -> StateSnapshot:
        return self._snapshot

    def reset(self) -> StateSnapshot:
        self._snapshot = StateSnapshot()
        return self._snapshot

    def apply(self, intent: Intent) -> Transition:
        spec = self._commands.spec_for(intent)
        cur = self._snapshot

        if intent == Intent.FOLLOW_REQUEST:
            new = StateSnapshot(SystemState.FOLLOW_REQUESTED, None, True, False)
        elif intent == Intent.SAFE_STOP_REQUEST:
            new = StateSnapshot(SystemState.PAUSED, None, False, True)
        elif intent in _SELECT_INTENTS:
            comp = self._tool_status.compartments[spec.compartment]
            new = StateSnapshot(SystemState.ACCESS_PENDING, comp, False, cur.stop_latched)
        elif intent in (Intent.CANCEL_PENDING_ACTION, Intent.CLOSE_COMPARTMENT):
            state = SystemState.PAUSED if cur.stop_latched else SystemState.STANDBY
            new = StateSnapshot(state, None, False, cur.stop_latched)
        elif intent == Intent.QUERY_TOOL_STATUS:
            new = cur
        else:  # pragma: no cover - every Intent is handled above
            raise ValueError(f"Unhandled intent {intent}")

        self._snapshot = new
        key = new.selected_compartment.key if new.selected_compartment else None
        text = spec.simulated_output.format(tool_status_report=self._tool_status.report(key))
        return Transition(new, text)
