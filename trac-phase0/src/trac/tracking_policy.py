"""Phase 0.1 motion states. No new identity can be acquired without the tag."""
from dataclasses import dataclass, replace
from enum import Enum
from math import atan2, degrees, hypot
from .navigation import Command, NavDecision, NavState, ZERO_COMMAND
from .human_pose import TORSO_LANDMARKS
from .target_memory import TargetStatus


class TrackingState(str, Enum):
    TAG_AND_POSE_VALID = "TAG_AND_POSE_VALID"
    TAG_VISIBLE_POSE_INVALID = "TAG_VISIBLE_POSE_INVALID"
    TAG_LOST_POSE_REACQUIRE = "TAG_LOST_POSE_REACQUIRE"
    TARGET_LOST_OR_AMBIGUOUS = "TARGET_LOST_OR_AMBIGUOUS"
    DISTANCE_HOLD = "DISTANCE_HOLD"


@dataclass(frozen=True)
class TrackingSnapshot:
    state: TrackingState
    reason: str
    center_error: float | None
    pose_available: bool
    confidence: float | None
    ambiguous: bool
    stable_frames: int
    reacquire_expires: float
    center_deadband: float
    turn_threshold: float
    events: tuple[tuple[str, int, float, float], ...]


class TrackingPolicy:
    def __init__(self, cfg):
        self.cfg = cfg
        self.events = {}
        self.reset()

    def reset(self):
        self.locked = None
        self.lock_time = self.result_id = None
        self.search_started = None
        self.stable = 0
        self.centered = False
        self.turning = False
        self.loss_started = None
        self.debounce_anchor = None
        self.debounce_stable = 0
        self.single_person = False
        self.steer = None

    def _event(self, name, active, now):
        count, total, start = self.events.get(name, (0, 0., None))
        if active and start is None:
            count, start = count+1, now
        if not active and start is not None:
            total, start = total+max(0., now-start), None
        self.events[name] = count, total, start

    def _shape(self, person):
        if person is None:
            return None
        points = [person.visible(n, self.cfg.human_pose.min_landmark_visibility) for n in TORSO_LANDMARKS]
        if any(p is None for p in points):
            return None
        cx = sum(p.x for p in points)/4
        cy = sum(p.y for p in points)/4
        scale = hypot((points[0].x+points[1].x-points[2].x-points[3].x)/2,
                      (points[0].y+points[1].y-points[2].y-points[3].y)/2)
        if scale < 1:
            return None
        return cx, cy, scale, tuple(((p.x-cx)/scale, (p.y-cy)/scale) for p in points)

    def _matches(self, old, new):
        gate = self.cfg.tracking.reacquire_gate_scale * old[2]
        error = max(hypot(a[0]-b[0], a[1]-b[1]) for a,b in zip(old[3], new[3]))
        return (hypot(new[0]-old[0],new[1]-old[1]) <= gate
                and .8 <= new[2]/old[2] <= 1.25
                and error <= self.cfg.tracking.reacquire_shape_error)

    def update(self, *, now, frame_size, assigned, pose, calibrated, target, pose_result, decision,
               tag_method="missing", duplicate=False):
        cfg, rules = self.cfg, self.cfg.tracking
        frame_ok = frame_size is not None
        tag = assigned is not None
        fresh = (pose_result is not None and 0 <= now-pose_result.frame_time <= cfg.human_pose.max_pose_age_s)
        available = bool(fresh and pose_result.poses)
        conflict = bool(target and (target.identity_conflict or target.person_changed))
        ambiguous = duplicate or conflict or bool(target and target.ambiguous)
        associated = bool(tag and target and target.status == TargetStatus.TAG_VERIFIED and fresh
                          and target.person is not None and not ambiguous)
        recovered = tag_method in ("local retry", "full retry")
        self._event("tag_loss", frame_ok and not tag and not duplicate, now)
        self._event("primary_miss", frame_ok and not duplicate and (not tag or recovered), now)
        self._event("recovered", recovered, now)
        self._event("duplicate", duplicate, now)
        self._event("conflict", conflict, now)
        self._event("stale_pose", pose_result is not None and not fresh, now)
        self._event("stale_frame", not frame_ok, now)
        error = None if not tag or not frame_ok else (float(assigned.center[0])-frame_size[0]/2)/(frame_size[0]/2)
        state = TrackingState.TARGET_LOST_OR_AMBIGUOUS
        reason = "Target lost or ambiguous"
        command = ZERO_COMMAND
        navstate = decision.state if decision.is_stop else NavState.TARGET_UNVERIFIED_STOP
        expiry = 0.

        if not frame_ok or not calibrated:
            reason = "Camera frame unavailable or calibration invalid"
            self.reset()
        elif duplicate:
            self.reset()
            reason = "Multiple tags share the assigned ID; target is ambiguous"
        elif associated and pose is not None:
            shape = self._shape(target.person)
            if (self.loss_started is not None and now-self.loss_started <= rules.pose_loss_debounce_s
                    and self.debounce_anchor is not None and shape is not None
                    and self._matches(self.debounce_anchor,shape)):
                self.stable = max(self.stable,self.debounce_stable)
            self.debounce_anchor = None
            self.single_person = len(pose_result.poses) == 1
            self.search_started = self.loss_started = None
            if pose_result.frame_id != self.result_id:
                self.stable = min(self.stable+1,cfg.navigation.required_valid_frames)
            self.result_id = pose_result.frame_id
            if self.stable >= cfg.navigation.required_valid_frames and not decision.is_stop:
                self.locked = self._shape(target.person)
                self.lock_time = now
            state = TrackingState.TAG_AND_POSE_VALID
            reason = decision.reason
            navstate = decision.state
            # Current pixels govern the forward interlock, before smoothed steering.
            offset = abs(error)
            limit = rules.center_deadband + (rules.center_hysteresis if self.centered else 0.)
            self.centered = offset <= limit
            edge = (float(assigned.corners[:,0].min())/frame_size[0] <= rules.frame_edge_margin
                    or float(assigned.corners[:,0].max())/frame_size[0] >= 1-rules.frame_edge_margin)
            self.turning = (self.turning and offset > rules.center_deadband) or offset >= rules.turn_threshold or edge
            hold = (decision.state == NavState.HOLD_POSITION and
                    decision.valid_frames >= cfg.navigation.required_valid_frames)
            if (pose.distance_m <= cfg.navigation.desired_distance_m
                    or (hold and self.stable >= cfg.navigation.required_valid_frames)):
                state = TrackingState.DISTANCE_HOLD
            if self.stable < cfg.navigation.required_valid_frames or decision.is_stop:
                reason = decision.reason if decision.is_stop else f"Acquiring tag-plus-pose ({self.stable}/{cfg.navigation.required_valid_frames})"
            elif not self.centered or self.turning:
                angle = degrees(atan2(float(assigned.center[0])-frame_size[0]/2,
                                      frame_size[0]/2 if self.fx is None else self.fx))
                turn = -cfg.navigation.angular_gain * angle * 3.141592653589793/180
                self.steer = turn if self.steer is None or self.steer*turn <= 0 else (
                    self.steer+cfg.navigation.smoothing_alpha*(turn-self.steer))
                angular = max(-cfg.navigation.max_angular_rps,min(cfg.navigation.max_angular_rps,self.steer))
                command = Command(0.,angular)
                navstate = NavState.ALIGN_LEFT if angular > 0 else NavState.ALIGN_RIGHT
                reason = "Tag at frame edge: rotate before advancing" if edge else (
                    "Sharp turn: recenter tag before advancing" if self.turning else "Centering AprilTag: rotate in place")
            else:
                self.steer = 0.
                command = Command(decision.command.linear_mps,0.)
                if pose.distance_m <= cfg.navigation.desired_distance_m:
                    command = Command(0.,command.angular_rps)
                    reason = "Distance hold: valid tag and pose inside following distance"
                elif command.linear_mps == 0 and not hold:
                    reason = decision.reason
        elif tag:
            debounce_safe = fresh and not pose_result.poses and self.single_person and not ambiguous
            if self.loss_started is None and debounce_safe and self.locked is not None:
                self.debounce_anchor,self.debounce_stable = self.locked,self.stable
            if not debounce_safe or (self.loss_started is not None and
                                     now-self.loss_started > rules.pose_loss_debounce_s):
                self.debounce_anchor = None
            self.locked = None
            if target and target.conflict_counted and fresh:
                if self.result_id != pose_result.frame_id:
                    self.stable += 1
                self.result_id = pose_result.frame_id
            else:
                self.stable = 0
                self.result_id = None
            self.centered = False
            if self.loss_started is None:
                self.loss_started = now
            state = TrackingState.TAG_VISIBLE_POSE_INVALID if not ambiguous else state
            detail = target.reason if target else "no person association"
            reason = "Tag visible, person association unavailable. " + detail
            if now-self.loss_started < rules.pose_loss_debounce_s and not ambiguous:
                reason += " (debouncing; velocity held at zero)"
        else:
            self.debounce_anchor = None
            self.stable = 0
            self.result_id = None
            person = target.person if target else None
            shape = self._shape(person)
            # Any extra visible person or a broken track ends search permission.
            plausible = (self.locked is not None and self.lock_time is not None
                         and fresh and len(pose_result.poses)==1 and not ambiguous
                         and target.person_visible and shape is not None
                         and person.confidence >= rules.reacquire_min_confidence
                         and target.confidence is not None and target.confidence >= rules.reacquire_min_confidence
                         and self._matches(self.locked,shape))
            if self.search_started is None:
                self.search_started = now
            expiry = min(self.search_started+rules.reacquire_timeout_s,
                         (self.lock_time or 0.)+cfg.human_pose.max_prediction_s)
            if plausible and now < expiry:
                state = TrackingState.TAG_LOST_POSE_REACQUIRE
                error = (shape[0]-frame_size[0]/2)/(frame_size[0]/2)
                angular = 0. if abs(error)<=rules.center_deadband else -max(-1.,min(1.,error))*rules.reacquire_max_rps
                command = Command(0.,angular)
                navstate = NavState.ALIGN_LEFT if angular>0 else NavState.ALIGN_RIGHT if angular<0 else NavState.HOLD_POSITION
                reason = "Tag lost: slow rotation toward the previously associated pose"
                self.locked = shape
            else:
                if not fresh:
                    detail = "no fresh pose result"
                elif len(pose_result.poses) != 1:
                    detail = f"{len(pose_result.poses)} visible poses; exactly one required"
                elif ambiguous:
                    detail = "person association ambiguous"
                elif self.locked is None:
                    detail = "no established pose-search permission; stable tag-plus-pose required"
                elif shape is None or not target.person_visible:
                    detail = "previous torso unavailable"
                elif not self._matches(self.locked,shape):
                    detail = "pose continuity mismatch"
                elif now >= expiry:
                    detail = "pose-search timeout"
                else:
                    detail = "pose-search confidence below threshold"
                reason = f"Tag lost: {detail}; stopped"
                self.locked = None
                expiry = 0.
        self._event("pose_loss", frame_ok and fresh and not available, now)
        self._event("association_loss", tag and available and not associated, now)
        events = tuple((k,n,total+(max(0.,now-start) if start is not None else 0.),
                        max(0.,now-start) if start is not None else 0.)
                       for k,(n,total,start) in self.events.items())
        snap = TrackingSnapshot(state, reason, error, available,
                                min(target.confidence, target.person.confidence) if target and target.person is not None
                                and target.confidence is not None else None, ambiguous,self.stable,expiry,
                                rules.center_deadband,rules.turn_threshold,events)
        return replace(decision,state=navstate,reason=reason,command=command),snap

    fx = None
