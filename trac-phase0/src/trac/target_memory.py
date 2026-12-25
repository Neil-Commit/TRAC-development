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
    identity_conflict: bool = False         
    conflict_counted: bool = False          
    conflict_progress: Optional[Tuple[int, int]] = None   
    sync_error_s: Optional[float] = None
    association_scores: Tuple[Optional[float], ...] = ()
    pose_detail: str = ""


@dataclass
class TargetStats:
    verified_frames: int = 0
    predicted_frames: int = 0
    loss_events: int = 0           
    reacquisitions: int = 0         
    identity_conflicts: int = 0    
    jump_rejections: int = 0       
    ambiguous_events: int = 0
    stale_pose_frames: int = 0     


def motion_allowed(obs: TargetObservation, stop_on_uncertain_person: bool) -> bool:
    if obs.identity_conflict:
        return False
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
class _Conflict:
    center: Point          
    scale: float
    t: float
    count: int             
    from_absence: bool      


@dataclass
class _Assoc:
    frame_id: int
    kind: str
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
    def __init__(self, cfg: HumanPoseConfig, stable_frames: int = 5):
        
        self._cfg = cfg
        self._stable_frames = max(1, int(stable_frames))
        self.stats = TargetStats()
        self.reset()

    def reset(self) -> None:
        
        self._anchor: Optional[_Anchor] = None
        self._conflict: Optional[_Conflict] = None
        self._last_verified_t: Optional[float] = None
        self._last_person: Optional[PersonPose] = None
        self._last_verified_result_id: Optional[int] = None
        self._prev_status: Optional[TargetStatus] = None
        self._ever_verified = False
        self._cache: Optional[_Assoc] = None
        self._sync_error = None
        self._pose_detail = ""
        self._scores = ()
        self._tag_hist: Deque[Tuple[float, Point, Optional[int]]] = deque()
        self._pred_person: Optional[PersonPose] = None
        self._pred_visible = False
        self._pred_result_id: Optional[int] = None
        self._pred_note = ""

    def no_frame(self, now: float) -> TargetObservation:
        """The camera delivered nothing: the target is lost (fail safe)."""
        self._tag_hist.clear()
        self._pose_detail = "no frame"
        self._clear_anchor()
        return self._finish(now, self._obs(now, TargetStatus.TARGET_LOST, "camera frame unavailable"))

    def update(self, *, now: float, frame_size: Tuple[int, int], calibrated: bool, assigned_visible: bool,
               tag_center: Optional[Point], tag_pose_valid: bool, pose_result: Optional[PoseResult],
               any_tag_visible: bool = False, frame_id: Optional[int] = None) -> TargetObservation:
        cfg = self._cfg
        res, fresh, age = self._classify_result(now, pose_result)
        self._pose_detail = "unavailable" if res is None else "stale" if not fresh else ""
        people: Tuple[PersonPose, ...] = (
            tuple(p for p in res.poses if p.confidence >= cfg.min_pose_confidence) if fresh and res else ())
        if assigned_visible and tag_center is not None:
            self._tag_hist.append((now, tag_center, frame_id))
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
                self._restart_conflict_count()
                return self._finish(now, obs(TargetStatus.POSE_INVALID,
                                             "assigned tag is visible but its metric pose is not valid"))
            if not fresh or res is None:
                self._expire(now)
                self._restart_conflict_count()
                why = "pose result is stale" if res is not None else "no pose result yet"
                return self._finish(now, obs(TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
                                             f"assigned tag visible but {why}: person not verified"))
            return self._tag_visible(now, frame_size, tag_center, res, people, obs)

        return self._tag_hidden(now, frame_size, res, fresh, people, any_tag_visible, obs)

    def _tag_visible(self, now, frame_size, tag_center, res, people, obs) -> TargetObservation:
        a = self._association(now, frame_size, tag_center, res, people)
        self._pose_detail = a.kind
        if self._conflict is not None:
            return self._conflict_step(now, frame_size, tag_center, a, obs)
        if a.kind != "ASSOCIATED":
            self._expire(now)
            return self._finish(now, obs(TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
                                         f"assigned tag visible but person not verified: {a.reason}",
                                         ambiguous=a.ambiguous))
        dx, dy = tag_center[0] - a.tag_at[0], tag_center[1] - a.tag_at[1]
        center_now = (a.center_pose[0] + dx, a.center_pose[1] + dy)
        if self._prev_status != TargetStatus.TAG_VERIFIED and self._anchor is not None:
            dt = min(max(0.0, now - self._anchor.update_t), self._cfg.max_prediction_s)
            if _dist(center_now, self._anchor.center) > self._gate(frame_size[0], dt, self._anchor.scale):
                return self._start_conflict(now, a, center_now, dx, dy, obs)
        reacquired = self._prev_status in (TargetStatus.PERSON_PREDICTED, TargetStatus.TARGET_LOST) and self._ever_verified
        self._set_verified(now, a, center_now, dx, dy)
        if reacquired:
            self.stats.reacquisitions += 1
        return self._finish(now, obs(TargetStatus.TAG_VERIFIED, "assigned tag is on exactly one person",
                                     person=self._last_person))

    def _set_verified(self, now: float, a: _Assoc, center_now: Point, dx: float, dy: float) -> None:
        self._anchor = _Anchor(center_now, _shift_box(a.bbox_pose, dx, dy), a.scale, now)
        self._last_verified_t = now
        self._last_verified_result_id = a.frame_id
        self._last_person = a.person.translated(dx, dy)
        self._ever_verified = True

    def _start_conflict(self, now, a: _Assoc, center_now: Point, dx: float, dy: float, obs) -> TargetObservation:
        """Tag reappeared on a person other than the one followed: stop, flag, count, discard the old prediction."""
        self.stats.identity_conflicts += 1
        from_absence = self._prev_status == TargetStatus.PERSON_PREDICTED
        self._drop_prediction()
        self._conflict = _Conflict(center_now, a.scale, now, 1, from_absence)
        person = a.person.translated(dx, dy)
        return self._finish(now, obs(
            TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
            "identity conflict: the assigned tag reappeared on a different person than the one followed; "
            f"stopped until the association is stable (1/{self._stable_frames})",
            person=person, person_changed=True, counted=True))

    def _conflict_step(self, now, frame_size, tag_center, a: _Assoc, obs) -> TargetObservation:
        c = self._conflict
        n = self._stable_frames
        if a.kind != "ASSOCIATED":
            c.count = 0
            return self._finish(now, obs(
                TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
                f"identity conflict: association not clean ({a.reason}); stable count restarted (0/{n})",
                ambiguous=a.ambiguous, counted=False))
        dx, dy = tag_center[0] - a.tag_at[0], tag_center[1] - a.tag_at[1]
        center_now = (a.center_pose[0] + dx, a.center_pose[1] + dy)
        person = a.person.translated(dx, dy)
        gate = self._gate(frame_size[0], max(0.0, now - c.t), c.scale)
        if _dist(center_now, c.center) > gate:
            c.count, c.center, c.t, c.scale = 0, center_now, now, a.scale or c.scale
            return self._finish(now, obs(
                TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
                f"identity conflict: the associated person changed again; stable count restarted (0/{n})",
                person=person, counted=False))
        c.count += 1
        c.center, c.t, c.scale = center_now, now, a.scale or c.scale
        if c.count >= n:
            return self._resolve_conflict(now, a, center_now, dx, dy, obs)
        return self._finish(now, obs(
            TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN,
            f"identity conflict: waiting for a stable, unambiguous association ({c.count}/{n})",
            person=person, counted=True))

    def _resolve_conflict(self, now, a: _Assoc, center_now: Point, dx: float, dy: float, obs) -> TargetObservation:
        from_absence = self._conflict.from_absence
        self._conflict = None
        self._set_verified(now, a, center_now, dx, dy)
        if from_absence:
            self.stats.reacquisitions += 1
        return self._finish(now, obs(
            TargetStatus.TAG_VERIFIED,
            f"identity conflict cleared: the new association was stable for {self._stable_frames} frames",
            person=self._last_person))

    def _restart_conflict_count(self) -> None:
        if self._conflict is not None:
            self._conflict.count = 0

    def _association(self, now, frame_size, tag_center, res, people) -> _Assoc:
        cached = self._cache
        if cached is not None and cached.frame_id == res.frame_id and cached.kind != "UNALIGNED":
            return cached
        cfg = self._cfg
        self._scores = ()
        tag_at = self._tag_center_at(res.frame_time, now, tag_center, res.frame_id)
        if tag_at is None:
            return _Assoc(res.frame_id, "UNALIGNED", "tag observation is not time-aligned with the pose result")
        if not people:
            a = (_Assoc(res.frame_id, "LOW_CONFIDENCE", "torso confidence below threshold") if res.poses
                 else _Assoc(res.frame_id, "NO_PEOPLE", "no person detected"))
        else:
            r = associate_tag_to_person(tag_at, people, cfg.tag_mount, cfg.association_margin,
                                        cfg.min_landmark_visibility)
            self._scores = r.scores
            if r.status != AssociationStatus.ASSOCIATED:
                kind = "INCOMPLETE_TORSO" if r.not_scorable == len(people) else r.status.value
                a = _Assoc(res.frame_id, kind, r.reason, ambiguous=r.status == AssociationStatus.AMBIGUOUS)
                if a.ambiguous:
                    self.stats.ambiguous_events += 1
            else:
                person = people[r.person_index]
                center = person.center(cfg.min_landmark_visibility)
                box = person.bbox(cfg.min_landmark_visibility)
                scale = _torso_length(person, cfg.min_landmark_visibility)
                a = _Assoc(res.frame_id, "ASSOCIATED", r.reason, person, tag_at, center, box, scale)
                if self._prev_status == TargetStatus.TAG_VERIFIED and self._anchor is not None:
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

    def _tag_center_at(self, t: float, now: float, current: Point, frame_id=None) -> Optional[Point]:
        tol = self._cfg.time_sync_tolerance_s
        self._sync_error = None
        if frame_id is not None:
            for stamp, point, index in reversed(self._tag_hist):
                if index == frame_id and abs(stamp - t) <= tol + _EPS:
                    self._sync_error = abs(stamp - t)
                    return point
        best = min(self._tag_hist, key=lambda e: abs(e[0] - t), default=None)
        if best is not None and abs(best[0] - t) <= tol + _EPS:
            self._sync_error = abs(best[0] - t)
            return best[1]
        if abs(now - t) <= tol + _EPS:   
            self._sync_error = abs(now - t)
            return current
        return None

    def _tag_hidden(self, now, frame_size, res, fresh, people, any_tag_visible, obs) -> TargetObservation:
        cfg = self._cfg
        in_conflict = self._conflict is not None
        self._conflict = None
        expired = self._expire(now)
        if self._anchor is None:
            if in_conflict:
                why = "assigned tag hidden during an identity conflict: no trustworthy association remains"
            elif expired:
                why = f"prediction expired after {cfg.max_prediction_s:.1f} s without the assigned tag"
            else:
                why = "assigned tag not visible" + (" (other tags are ignored)" if any_tag_visible else "")
            return self._finish(now, obs(TargetStatus.TARGET_LOST, why))

        anchor = self._anchor
        if self._prev_status != TargetStatus.PERSON_PREDICTED:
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
        return self._finish(now, obs(TargetStatus.PERSON_PREDICTED, reason,
                                     person=self._pred_person if self._pred_visible else None,
                                     predicted=True, visible=self._pred_visible))

    def _gate(self, frame_width: int, dt: float, scale: float) -> float:
        return self._cfg.max_target_speed * frame_width * dt + 0.5 * scale

    def _classify_result(self, now: float, res: Optional[PoseResult]):
        if res is None:
            return None, False, None
        age = now - res.frame_time
        if age < -_EPS:                 # a result from the future cannot belong to this frame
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

    def _drop_prediction(self) -> None:
        """Forget the followed person (anchor and prediction), but leave any conflict state alone."""
        self._anchor = None
        self._last_person = None
        self._pred_person = None
        self._pred_visible = False
        self._cache = None

    def _clear_anchor(self) -> None:
        self._drop_prediction()
        self._conflict = None

    def _obs(self, now: float, status: TargetStatus, reason: str, *, person: Optional[PersonPose] = None,
             predicted: bool = False, visible: bool = False, ambiguous: bool = False,
             person_changed: bool = False, counted: bool = False, people: Tuple[PersonPose, ...] = (),
             age: Optional[float] = None) -> TargetObservation:
        since = None if self._last_verified_t is None else max(0.0, now - self._last_verified_t)
        if status == TargetStatus.TAG_VERIFIED:
            confidence: Optional[float] = 1.0
        elif status == TargetStatus.PERSON_PREDICTED and since is not None:
            confidence = max(0.0, 1.0 - since / self._cfg.max_prediction_s)
        else:
            confidence = None
        c = self._conflict
        matched = self._pose_detail not in ("", "unavailable", "no frame", "stale")
        return TargetObservation(
            pose_detail=self._pose_detail, sync_error_s=self._sync_error if matched else None,
            association_scores=self._scores if matched else (),
            status=status, reason=reason, person=person, person_is_predicted=predicted,
            person_visible=visible if predicted else person is not None,
            anchor_bbox=None if self._anchor is None else self._anchor.bbox,
            since_verified_s=since, confidence=confidence, num_people=len(people), ambiguous=ambiguous,
            person_changed=person_changed, pose_age_s=age, people=people,
            identity_conflict=c is not None, conflict_counted=counted and c is not None,
            conflict_progress=None if c is None else (c.count, self._stable_frames))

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
