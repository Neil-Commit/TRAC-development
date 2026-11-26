from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Tuple

from .config import HumanPoseConfig
from .human_pose import PersonPose, PoseResult
from .target_association import AssociationStatus, associate_tag_to_person

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]
_EPS = 1e-6


class TargetStatus(str, Enum):
    TAG_VERIFIED = "TAG_VERIFIED"
    TAG_VISIBLE_PERSON_UNCERTAIN = "TAG_VISIBLE_PERSON_UNCERTAIN"
    PERSON_PREDICTED = "PERSON_PREDICTED"
    TARGET_LOST = "TARGET_LOST"
    UNCALIBRATED = "UNCALIBRATED"
    POSE_INVALID = "POSE_INVALID"


@dataclass(frozen=True, eq=False)
class TargetObservation:
    status: TargetStatus
    reason: str
    person: Optional[PersonPose]           
    person_is_predicted: bool
    person_visible: bool                  
    anchor_bbox: Optional[Box]            
    since_verified_s: Optional[float]      
    confidence: Optional[float]            
    num_people: int
    ambiguous: bool
    person_changed: bool                   
    pose_age_s: Optional[float]
    people: Tuple[PersonPose, ...] = ()    


@dataclass
class TargetStats:
    verified_frames: int = 0
    predicted_frames: int = 0
    loss_events: int = 0           
    reacquisitions: int = 0        
    person_changes: int = 0        
    jump_rejections: int = 0       
    ambiguous_events: int = 0
    stale_pose_frames: int = 0     


def motion_allowed(obs: TargetObservation, stop_on_uncertain_person: bool) -> bool:
    if obs.status == TargetStatus.TAG_VERIFIED:
        return True
    if obs.status == TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN:
        return (not stop_on_uncertain_person) and not obs.ambiguous
    return False


@dataclass
class _Anchor:
    center: Point
    bbox: Optional[Box]
    scale: float           
    update_t: float


@dataclass
class _Assoc:
    frame_id: int
    kind: str               # ASSOCIATED | AMBIGUOUS | NO_MATCH | NO_PEOPLE | JUMP | UNALIGNED
    reason: str
    person: Optional[PersonPose] = None
    tag_at: Optional[Point] = None          
    center_pose: Optional[Point] = None
    bbox_pose: Optional[Box] = None
    scale: float = 0.0
    ambiguous: bool = False


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _shift_box(box: Optional[Box], dx: float, dy: float) -> Optional[Box]:
    return None if box is None else (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


class TargetMemory:
    def __init__(self, cfg: HumanPoseConfig):
        self._cfg = cfg
        self.stats = TargetStats()
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self._anchor: Optional[_Anchor] = None
        self._last_verified_t: Optional[float] = None
        self._last_person: Optional[PersonPose] = None
        self._last_verified_result_id: Optional[int] = None
        self._prev_status: Optional[TargetStatus] = None
        self._ever_verified = False
        self._cache: Optional[_Assoc] = None
        self._tag_hist: Deque[Tuple[float, Point]] = deque()
        self._pred_person: Optional[PersonPose] = None
        self._pred_visible = False
        self._pred_result_id: Optional[int] = None
        self._pred_note = ""

    def no_frame(self, now: float) -> TargetObservation:
        """The camera delivered nothing: (fail safe)."""
        self._clear_anchor()
        return self._finish(now, self._obs(now, TargetStatus.TARGET_LOST, "camera frame unavailable"))

    # ---------------------------------------------------------------------- update
    def update(self, *, now: float, frame_size: Tuple[int, int], calibrated: bool, assigned_visible: bool,
               tag_center: Optional[Point], tag_pose_valid: bool, pose_result: Optional[PoseResult],
               any_tag_visible: bool = False) -> TargetObservation:
        cfg = self._cfg
        res, fresh, age = self._classify_result(now, pose_result)
        people: Tuple[PersonPose, ...] = (
            tuple(p for p in res.poses if p.confidence >= cfg.min_pose_confidence) if fresh and res else ())
        if assigned_visible and tag_center is not None:
            self._tag_hist.append((now, tag_center))
        while self._tag_hist and now - self._tag_hist[0][0] > 2.0 * cfg.max_pose_age_s + 1.0:
            self._tag_hist.popleft()

        def obs(status, reason, **kw):
            return self._obs(now, status, reason, people=people, age=age, **kw)

        if not calibrated:
            self._clear_anchor()
            return self._finish(now, obs(TargetStatus.UNCALIBRATED,
                                         "camera calibration is missing or invalid for this frame"))

        if assigned_visible:
            if not tag_pose_valid or tag_center is None:
                self._expire(now)
                return self._finish(now, obs(TargetStatus.POSE_INVALID,
                                             "assigned tag is visible but its metric pose is not valid"))
            if not fresh or res is None:
                self._expire(now)
                why = "pose result is stale" if res is not None else "no pose result yet"
                return self._finish(now, obs(TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
                                             f"assigned tag visible but {why}: person not verified"))
            return self._tag_visible(now, frame_size, tag_center, res, people, obs)

        return self._tag_hidden(now, frame_size, res, fresh, people, any_tag_visible, obs)

    # ------------------------------------------------------------------- tag visible
    def _tag_visible(self, now, frame_size, tag_center, res, people, obs) -> TargetObservation:
        a = self._association(now, frame_size, tag_center, res, people)
        if a.kind != "ASSOCIATED":
            self._expire(now)
            return self._finish(now, obs(TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
                                         f"assigned tag visible but person not verified: {a.reason}",
                                         ambiguous=a.ambiguous))
        dx, dy = tag_center[0] - a.tag_at[0], tag_center[1] - a.tag_at[1]
        center_now = (a.center_pose[0] + dx, a.center_pose[1] + dy)
        changed = False
        if self._prev_status != TargetStatus.TAG_VERIFIED and self._anchor is not None:
            dt = min(max(0.0, now - self._anchor.update_t), self._cfg.max_prediction_s)
            if _dist(center_now, self._anchor.center) > self._gate(frame_size[0], dt, self._anchor.scale):
                changed = True
                self.stats.person_changes += 1
        if self._prev_status in (TargetStatus.PERSON_PREDICTED, TargetStatus.TARGET_LOST) and self._ever_verified:
            self.stats.reacquisitions += 1          # the tag was absent after a verification, and is back
        self._anchor = _Anchor(center_now, _shift_box(a.bbox_pose, dx, dy), a.scale, now)
        self._last_verified_t = now
        self._last_verified_result_id = res.frame_id
        person_now = a.person.translated(dx, dy)
        self._last_person = person_now
        self._ever_verified = True
        note = " (reacquired on a different person than predicted)" if changed else ""
        return self._finish(now, obs(TargetStatus.TAG_VERIFIED, "assigned tag is on exactly one person" + note,
                                     person=person_now, person_changed=changed))

    def _association(self, now, frame_size, tag_center, res, people) -> _Assoc:
        cached = self._cache
        if cached is not None and cached.frame_id == res.frame_id and cached.kind != "UNALIGNED":
            return cached
        cfg = self._cfg
        tag_at = self._tag_center_at(res.frame_time, now, tag_center)
        if tag_at is None:      # not cached: retried next frame
            return _Assoc(res.frame_id, "UNALIGNED", "tag observation is not time-aligned with the pose result")
        if not people:
            a = _Assoc(res.frame_id, "NO_PEOPLE", "no person detected")
        else:
            r = associate_tag_to_person(tag_at, people, cfg.tag_mount, cfg.association_margin,
                                        cfg.min_landmark_visibility)
            if r.status != AssociationStatus.ASSOCIATED:
                a = _Assoc(res.frame_id, r.status.value, r.reason, ambiguous=r.status == AssociationStatus.AMBIGUOUS)
                if a.ambiguous:
                    self.stats.ambiguous_events += 1
            else:
                person = people[r.person_index]
                center = person.center(cfg.min_landmark_visibility)
                box = person.bbox(cfg.min_landmark_visibility)
                scale = _torso_length(person, cfg.min_landmark_visibility)
                a = _Assoc(res.frame_id, "ASSOCIATED", r.reason, person, tag_at, center, box, scale)
                if self._prev_status == TargetStatus.TAG_VERIFIED and self._anchor is not None:
                    # Strictly continuous tracking: the associated person may not teleport.
                    dx, dy = tag_center[0] - tag_at[0], tag_center[1] - tag_at[1]
                    moved = _dist((center[0] + dx, center[1] + dy), self._anchor.center)
                    allowed = self._gate(frame_size[0], max(0.0, now - self._anchor.update_t), self._anchor.scale)
                    if moved > allowed:
                        a = _Assoc(res.frame_id, "JUMP",
                                   f"associated person jumped {moved:.0f}px (plausible up to {allowed:.0f}px): "
                                   "possible person switch")
                        self.stats.jump_rejections += 1
        self._cache = a
        return a

    def _tag_center_at(self, t: float, now: float, current: Point) -> Optional[Point]:
        tol = self._cfg.time_sync_tolerance_s
        best = min(self._tag_hist, key=lambda e: abs(e[0] - t), default=None)
        if best is not None and abs(best[0] - t) <= tol + _EPS:
            return best[1]
        if abs(now - t) <= tol + _EPS:   # result is as new as the frame itself
            return current
        return None

    # ------------------------------------------------------------------- tag hidden
    def _tag_hidden(self, now, frame_size, res, fresh, people, any_tag_visible, obs) -> TargetObservation:
        cfg = self._cfg
        expired = self._expire(now)
        if self._anchor is None:
            why = (f"prediction expired after {cfg.max_prediction_s:.1f} s without the assigned tag"
                   if expired else "assigned tag not visible" + (" (other tags are ignored)" if any_tag_visible else ""))
            return self._finish(now, obs(TargetStatus.TARGET_LOST, why))

        anchor = self._anchor
        if self._prev_status != TargetStatus.PERSON_PREDICTED:     # prediction starts here
            self._pred_person = self._last_person
            self._pred_visible = self._last_person is not None
            self._pred_result_id = self._last_verified_result_id
            self._pred_note = ""

        if fresh and res is not None and res.frame_id != self._pred_result_id:
            self._pred_result_id = res.frame_id
            dt = min(max(0.0, res.frame_time - anchor.update_t), cfg.reacquire_gap_cap_s)
            gate = self._gate(frame_size[0], dt, anchor.scale)
            near = []
            for p in people:
                c = p.center(cfg.min_landmark_visibility)
                if c is not None:
                    near.append((_dist(c, anchor.center), c, p))
            inside = [e for e in near if e[0] <= gate]
            if len(inside) >= 2:
                self.stats.ambiguous_events += 1
                self._clear_anchor()
                return self._finish(now, obs(
                    TargetStatus.TARGET_LOST,
                    f"ambiguous: {len(inside)} people near the predicted position (another person entered "
                    "the target region); the tag must be seen again", ambiguous=True))
            if len(inside) == 1:
                _, c, p = inside[0]
                anchor.center, anchor.bbox, anchor.update_t = c, p.bbox(cfg.min_landmark_visibility), res.frame_time
                anchor.scale = _torso_length(p, cfg.min_landmark_visibility) or anchor.scale
                self._pred_person, self._pred_visible, self._pred_note = p, True, ""
            else:
                self._pred_visible = False
                if near:
                    nearest = min(e[0] for e in near)
                    self.stats.jump_rejections += 1
                    self._pred_note = (f"rejected a person {nearest:.0f}px from the last known position "
                                       f"(plausible up to {gate:.0f}px)")
                else:
                    self._pred_note = "target not visible in the latest pose result"
        elif res is None or not fresh:
            self._pred_note = self._pred_note or "no fresh pose result"

        since = now - (self._last_verified_t if self._last_verified_t is not None else now)
        reason = (f"assigned tag hidden for {since:.1f} s; following the previously verified person visually "
                  "(zero velocity)" + (f"; {self._pred_note}" if self._pred_note else ""))
        return self._finish(now, obs(TargetStatus.PERSON_PREDICTED, reason, person=self._pred_person if self._pred_visible else None,
                                     predicted=True, visible=self._pred_visible))

    # -------------------------------------------------------------------- helpers
    def _gate(self, frame_width: int, dt: float, scale: float) -> float:
        return self._cfg.max_target_speed * frame_width * dt + 0.5 * scale

    def _classify_result(self, now: float, res: Optional[PoseResult]):
        if res is None:
            return None, False, None
        age = now - res.frame_time
        if age < -_EPS:                 
            return res, False, age
        if age > self._cfg.max_pose_age_s + _EPS:
            self.stats.stale_pose_frames += 1
            return res, False, age
        return res, True, age

    def _expire(self, now: float) -> bool:
        if (self._anchor is not None and self._last_verified_t is not None
                and now - self._last_verified_t > self._cfg.max_prediction_s):
            self._clear_anchor()
            return True
        return False

    def _clear_anchor(self) -> None:
        self._anchor = None
        self._last_person = None
        self._pred_person = None
        self._pred_visible = False
        self._cache = None

    def _obs(self, now: float, status: TargetStatus, reason: str, *, person: Optional[PersonPose] = None,
             predicted: bool = False, visible: bool = False, ambiguous: bool = False, changed: bool = False,
             person_changed: bool = False, people: Tuple[PersonPose, ...] = (), age: Optional[float] = None
             ) -> TargetObservation:
        since = None if self._last_verified_t is None else max(0.0, now - self._last_verified_t)
        if status == TargetStatus.TAG_VERIFIED:
            confidence: Optional[float] = 1.0
        elif status == TargetStatus.PERSON_PREDICTED and since is not None:
            confidence = max(0.0, 1.0 - since / self._cfg.max_prediction_s)
        else:
            confidence = None
        return TargetObservation(
            status=status, reason=reason, person=person, person_is_predicted=predicted,
            person_visible=visible if predicted else person is not None,
            anchor_bbox=None if self._anchor is None else self._anchor.bbox,
            since_verified_s=since, confidence=confidence, num_people=len(people), ambiguous=ambiguous,
            person_changed=person_changed or changed, pose_age_s=age, people=people)

    def _finish(self, now: float, o: TargetObservation) -> TargetObservation:
        prev, st = self._prev_status, self.stats
        if o.status == TargetStatus.TAG_VERIFIED:
            st.verified_frames += 1
        elif o.status == TargetStatus.PERSON_PREDICTED:
            st.predicted_frames += 1
        if (o.status == TargetStatus.TARGET_LOST and prev not in (None, TargetStatus.TARGET_LOST,
                                                                  TargetStatus.UNCALIBRATED)
                and self._ever_verified):
            st.loss_events += 1
        self._prev_status = o.status
        return o


def _torso_length(person: PersonPose, min_visibility: float) -> float:
    from .target_association import mount_region

    region = mount_region(person, "torso", min_visibility)
    if region is not None:
        return region.torso_length
    box = person.bbox(min_visibility)
    return 0.0 if box is None else 0.3 * (box[3] - box[1])
