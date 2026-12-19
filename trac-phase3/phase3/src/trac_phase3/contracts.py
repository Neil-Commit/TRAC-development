"""Phase 3 messages. All times are process-independent host monotonic seconds."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite

VERSION = 1
MAX_V, MAX_W = 0.5, 1.0


class Intent(str, Enum):
    FOLLOW = "FOLLOW_REQUEST"
    STOP = "SAFE_STOP_REQUEST"
    OPEN_ENGINE = "SELECT_ENGINE_TOOLS"
    OPEN_CHASSIS = "SELECT_CHASSIS_TOOLS"
    OPEN_ELECTRICAL = "SELECT_ELECTRICAL_TOOLS"
    QUERY_STATUS = "QUERY_TOOL_STATUS"
    CANCEL = "CANCEL_PENDING_ACTION"


class State(str, Enum):
    STARTING = "STARTING"
    HEALTHY = "HEALTHY"
    STALE = "STALE"
    FAULT = "FAULT"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class WorkerHealth:
    state: State
    last_event: float
    error: str = ""
    restarts: int = 0
    sequence: int = 0


@dataclass(frozen=True)
class TrackingObservation:
    tag_id: int | None
    tag_visible: bool
    person_verified: bool
    identity_conflict: bool
    person_changed: bool
    conflict_progress: tuple[int, int] | None
    distance_m: float | None
    angle_deg: float | None
    suggested_forward_mps: float
    suggested_turn_rps: float
    valid: bool
    reason: str
    status: str
    ambiguous: bool
    pose_expires: float


@dataclass(frozen=True)
class VoiceIntent:
    intent: Intent
    compartment: str | None = None
    transcript_summary: str = ""  # Approved command label only
    report: str = ""


@dataclass(frozen=True)
class ObstacleObservation:
    stop_required: bool
    closest_distance_m: float


@dataclass(frozen=True)
class WorkerEvent:
    source: str
    sequence: int
    timestamp_monotonic: float
    payload: TrackingObservation | VoiceIntent | ObstacleObservation | WorkerHealth
    contract_version: int = VERSION


@dataclass(frozen=True)
class SupervisorDecision:
    decision_id: int
    motion_authorized: bool
    forward_mps: float
    turn_rps: float
    reason: str
    blocking_sources: tuple[str, ...]
    compartment: str
    expires: float


@dataclass(frozen=True)
class ActuatorCommand:
    decision_id: int
    forward_mps: float
    turn_rps: float
    expires: float

    @classmethod
    def from_decision(cls, d):
        if not d.motion_authorized or d.blocking_sources:
            return cls(d.decision_id, 0., 0., d.expires)
        return cls(d.decision_id, d.forward_mps, d.turn_rps, d.expires)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def bounded(v, w):
    return number(v) and number(w) and 0 <= v <= MAX_V and abs(w) <= MAX_W
