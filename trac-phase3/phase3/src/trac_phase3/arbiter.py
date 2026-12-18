from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time


class Intent(str, Enum):
    FOLLOW = "FOLLOW_REQUEST"
    STOP = "SAFE_STOP_REQUEST"
    OPEN_ENGINE = "SELECT_ENGINE_TOOLS"
    OPEN_CHASSIS = "SELECT_CHASSIS_TOOLS"
    OPEN_ELECTRICAL = "SELECT_ELECTRICAL_TOOLS"
    QUERY_STATUS = "QUERY_TOOL_STATUS"
    CANCEL = "CANCEL_PENDING_ACTION"


@dataclass(frozen=True)
class Tracking:
    received_at: float
    forward_mps: float
    turn_rps: float
    valid: bool
    reason: str = ""


@dataclass(frozen=True)
class Decision:
    forward_mps: float = 0.0
    turn_rps: float = 0.0
    reason: str = "standby"
    compartment: str = ""


class Arbiter:
    """Fail-closed supervisor. The Webots bridge receives output from this class only."""
    def __init__(self, tracking_ttl_s: float = 0.6):
        self.tracking_ttl_s = tracking_ttl_s
        self.follow_enabled = False
        self.stop_latched = True
        self.worker_ok = False
        self.tracking: Tracking | None = None
        self.compartment = ""

    def worker_health(self, healthy: bool) -> None:
        if self.worker_ok and not healthy:
            self.follow_enabled = False
            self.stop_latched = True
        self.worker_ok = healthy

    def update_tracking(self, tracking: Tracking) -> None:
        self.tracking = tracking

    def intent(self, intent: Intent) -> str:
        if intent == Intent.CANCEL:
            self.stop_latched = True
            self.follow_enabled = False
            self.compartment = ""
            return "Pending simulated action cancelled; stopped"
        if intent == Intent.QUERY_STATUS:
            return f"Status query: {'following enabled' if self.follow_enabled and not self.stop_latched else 'stopped'}"
        if intent == Intent.STOP:
            self.stop_latched = True
            self.follow_enabled = False
            self.compartment = ""
            return "STOP latched"
        if intent == Intent.FOLLOW:
            if not self.worker_ok:
                return "FOLLOW refused: workers are not healthy"
            self.stop_latched = False
            self.follow_enabled = True
            self.compartment = ""
            return "FOLLOW enabled; waiting for valid tracking"
        compartment = intent.value.removeprefix("SELECT_").removesuffix("_TOOLS").lower()
        current = self.decision()
        if current.forward_mps != 0 or current.turn_rps != 0:
            return "Compartment request refused while moving"
        self.follow_enabled = False
        self.stop_latched = True
        self.compartment = compartment
        return f"Simulated {compartment} compartment open"

    def decision(self, now: float | None = None) -> Decision:
        now = time.monotonic() if now is None else now
        if not self.worker_ok:
            return Decision(reason="worker fault")
        if self.stop_latched or not self.follow_enabled:
            return Decision(reason="stopped" if self.stop_latched else "follow not enabled")
        t = self.tracking
        if t is None or now - t.received_at > self.tracking_ttl_s or now < t.received_at:
            return Decision(reason="tracking stale")
        if not t.valid or not math.isfinite(t.forward_mps) or not math.isfinite(t.turn_rps):
            return Decision(reason=t.reason or "tracking invalid")
        return Decision(t.forward_mps, t.turn_rps, "following")

    def worker_restarted(self) -> None:
        self.worker_ok = False
        self.follow_enabled = False
        self.stop_latched = True
        self.tracking = None

