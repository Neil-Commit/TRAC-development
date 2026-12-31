"""Phase 3 messages. All times are process-independent host monotonic seconds."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from .localization.base import LocalizationSample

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
    CLOSE = "CLOSE_COMPARTMENT"


OPEN_REQUESTS = {Intent.OPEN_ENGINE: "ENGINE", Intent.OPEN_CHASSIS: "CHASSIS",
                 Intent.OPEN_ELECTRICAL: "ELECTRICAL"}
COMPARTMENTS = tuple(OPEN_REQUESTS.values())


class DrawerAction(str, Enum):
    HOLD = "HOLD"
    OPEN = "OPEN"
    CLOSE = "CLOSE"


@dataclass(frozen=True)
class DrawerCommand:
    action: DrawerAction = DrawerAction.HOLD
    compartment: str = ""
    action_id: int = 0
    target_m: float = 0.


HOLD = DrawerCommand()


@dataclass(frozen=True)
class DrawerFeedback:
    timestamp: float
    positions: tuple[float, float, float] = (0., 0., 0.)
    stationary: bool = False
    applied_id: int = 0
    fault: bool = False
    supported: bool = True
    yaw_rad: float | None = None
    position_xy: tuple[float, float] | None = None
    bridge_session: int = 0


@dataclass(frozen=True)
class CompartmentSensor:
    name: str
    capability: str
    closed: bool | None = None
    angle_deg: float | None = None
    extension_m: float | None = None


@dataclass(frozen=True)
class ActuatorFeedback:
    timestamp: float
    session: int
    acknowledged: int
    bench: bool
    enabled: bool
    stationary: bool | None = None
    fault: bool = False
    emergency: bool = False
    ir_blocked: bool | None = None
    sensors: tuple[CompartmentSensor, ...] = ()
    localization: LocalizationSample | None = None


@dataclass(frozen=True)
class DrawerStatus:
    name: str
    state: str
    percent: int | None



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
    pose_ms: float = 0.
    pose_completed: int = 0
    pose_dropped: int = 0
    frame_seq: int = 0
    processing_ms: float = 0.
    tracking_state: str = ""
    reference_tag_id: int | None = None
    reacquire_authorized: bool = False
    reacquire_expires: float = 0.
    person_visible: bool = False
    num_people: int = 0
    association_confidence: float | None = None
    tag_center_x: float | None = None
    center_error: float | None = None
    center_deadband: float = 0.
    turn_threshold: float = 0.
    events: tuple = ()
    stable_tag_pose: bool = False
    capture_pose: tuple[float, float, float] | None = None
    bridge_session: int = 0
    tag_method: str = ""
    tag_ms: float = 0.
    retry_deferred: bool = False
    frame_gap: int = 0
    interval_ms: float = 0.
    delivery_ms: float | None = None
    queue_ms: float | None = None
    decode_ms: float = 0.
    published: float | None = None
    pose_frame: int | None = None
    pose_capture: float | None = None
    pose_submitted: float | None = None
    pose_ready: float | None = None


@dataclass(frozen=True)
class VoiceIntent:
    intent: Intent
    compartment: str | None = None
    transcript_summary: str = ""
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
class LastObservedPosition:
    tag_id: int
    captured: float
    x_m: float | None
    y_m: float | None
    range_m: float
    bearing_deg: float
    confidence: float | None = None

    def label(self):
        if self.x_m is None:
            return f"Camera {self.range_m:.2f} m · {self.bearing_deg:+.1f}°"
        return f"X {self.x_m:.2f} m · Y {self.y_m:.2f} m"


@dataclass(frozen=True)
class RecoveryProgress:
    outcome: str
    cause: str
    leg: int
    travel_deg: float
    start_deg: float | None
    target_deg: float | None
    remaining_s: float | None
    pauses: int
    fresh_frames: int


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
    drawer: DrawerCommand = HOLD
    drawers: tuple[DrawerStatus, ...] = ()
    recovery: str = ""
    scan_not_before: float | None = None
    last_observed_position: LastObservedPosition | None = None
    recovery_progress: RecoveryProgress | None = None


@dataclass(frozen=True)
class ActuatorCommand:
    decision_id: int
    forward_mps: float
    turn_rps: float
    expires: float
    drawer: DrawerCommand = HOLD

    @classmethod
    def from_decision(cls, d):
        # Wheel inhibition during compartment access must still allow a leased drawer action.
        if d.drawer != HOLD and not d.motion_authorized and not (d.forward_mps or d.turn_rps):
            return cls(d.decision_id, 0., 0., d.expires, d.drawer)
        if d.drawer != HOLD or not d.motion_authorized or d.blocking_sources:
            return cls(d.decision_id, 0., 0., d.expires)
        return cls(d.decision_id, d.forward_mps, d.turn_rps, d.expires)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def bounded(v, w):
    return number(v) and number(w) and 0 <= v <= MAX_V and abs(w) <= MAX_W
