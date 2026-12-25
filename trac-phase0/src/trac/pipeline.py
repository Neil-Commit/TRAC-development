from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .calibration import CameraCalibration, calibration_problem
from .config import AppConfig, HumanPoseConfig
from .detector import AprilTagDetector, TagDetection
from .human_pose import PoseResult, PoseSchedule, PoseSource, PoseStats
from .tracking_policy import TrackingPolicy, TrackingSnapshot
from .navigation import NavDecision, NavigationPolicy, NavInput
from .pose import TagPose, compute_pose
from .target_memory import TargetMemory, TargetObservation, TargetStatus, motion_allowed


def split_detections(detections: List[TagDetection], assigned_id: int
                     ) -> Tuple[List[TagDetection], List[TagDetection]]:
    """Return (detections with the assigned ID, all other detections)."""
    assigned = [d for d in detections if d.tag_id == assigned_id]
    others = [d for d in detections if d.tag_id != assigned_id]
    return assigned, others


@dataclass(frozen=True, eq=False)
class FrameResult:
    frame_size: Optional[Tuple[int, int]]
    detections: List[TagDetection]
    assigned: Optional[TagDetection]
    other_ids: List[int]
    calibrated: bool
    calibration_note: str
    calibration: Optional[CameraCalibration]
    pose: Optional[TagPose]
    pose_rejection: Optional[str]
    nav_input: NavInput
    decision: NavDecision
    frame_id: int = 0
    frame_time: float = 0.0
    pose_result: Optional[PoseResult] = None          # newest human-pose result (may be older than the frame)
    target: Optional[TargetObservation] = None
    tracking: Optional[TrackingSnapshot] = None
    pose_stats: Optional[PoseStats] = None
    tag_method: str = "missing"
    retry_box: Optional[Tuple[int, int, int, int]] = None
    tag_ms: float = 0.
    pose_mode: str = "fixed"
    pose_skipped: int = 0
    tag_hz: float = 0.
    pose_hz: float = 0.
    tag_velocity: float = 0.
    landmark_threshold: float = .5


class TracPipeline:
    def __init__(self, cfg: AppConfig, calibration: Optional[CameraCalibration],
                 calibration_load_note: str = "",
                 detector: Optional[AprilTagDetector] = None,
                 policy: Optional[NavigationPolicy] = None,
                 pose_source: Optional[PoseSource] = None,
                 target_memory: Optional[TargetMemory] = None):
        self._cfg = cfg
        self._calibration = calibration
        self._load_note = calibration_load_note
        self._detector = detector or AprilTagDetector(cfg.tag)
        self.policy = policy or NavigationPolicy(cfg.navigation)
        self._pose_source = pose_source
        self._pose_cfg: HumanPoseConfig = cfg.human_pose
        self.target_memory: Optional[TargetMemory] = (
            (target_memory or TargetMemory(cfg.human_pose, stable_frames=cfg.navigation.required_valid_frames))
            if pose_source is not None else None)
        self._frame_id = 0
        self._rate_start = None
        self._rates = (0., 0.)
        self._ignore_pose_through = 0
        self._schedule = PoseSchedule(cfg.human_pose)
        self._stable_policy = None
        self.tracking_policy = TrackingPolicy(cfg) if pose_source is not None else None
        if self.tracking_policy and calibration is not None:
            self.tracking_policy.fx = calibration.fx

    @property
    def pose_enabled(self) -> bool:
        return self._pose_source is not None

    def reset(self) -> None:
        self._reset_observations()
        self.policy.reset()
        self._stable_policy = None
        if self.tracking_policy is not None:
            self.tracking_policy.reset()
        if self.target_memory is not None:
            self.target_memory.reset()

    def _reset_observations(self):
        self._ignore_pose_through = self._frame_id
        self._rate_start = None
        self._rates = (0., 0.)
        self._schedule = PoseSchedule(self._pose_cfg)
        if isinstance(self._detector, AprilTagDetector):
            self._detector.reset()

    def close(self) -> None:
        if self._pose_source is not None:
            self._pose_source.close()

    def process(self, frame: np.ndarray, frame_time: Optional[float] = None) -> FrameResult:
        """Process one camera frame. ``frame_time`` is its capture time on the monotonic clock (defaults to now);
        pose results are matched to frames by this time, so an old result is never used for a newer frame."""
        now = time.monotonic() if frame_time is None else frame_time
        self._frame_id += 1
        height, width = frame.shape[:2]
        frame_size = (width, height)
        started = time.perf_counter()
        if isinstance(self._detector, AprilTagDetector):
            detections = self._detector.detect(frame, now)
        else:
            detections = self._detector.detect(frame)
        tag_ms = (time.perf_counter() - started) * 1000
        assigned_list, others = split_detections(detections, self._cfg.tag.assigned_id)
        method = getattr(self._detector, "method", "primary" if assigned_list else "missing")

        note = calibration_problem(self._calibration, frame_size, self._cfg.calibration.max_rms_error_px)
        if note is not None and self._calibration is None and self._load_note:
            note = self._load_note
        calibrated = note is None

        pose: Optional[TagPose] = None
        rejection: Optional[str] = None
        assigned: Optional[TagDetection] = None
        if len(assigned_list) > 1:
            rejection = "Multiple tags share the assigned ID; target is ambiguous"
        elif assigned_list:
            assigned = assigned_list[0]
            if calibrated:
                result = compute_pose(
                    assigned.corners, assigned.tag_id, self._cfg.tag.size_m,
                    self._calibration.camera_matrix, self._calibration.dist_coeffs,
                    self._cfg.pose,
                )
                pose, rejection = result.pose, result.rejection_reason

        target: Optional[TargetObservation] = None
        pose_result: Optional[PoseResult] = None
        if self._pose_source is not None:
            schedule = self._schedule
            x = None if assigned is None else float(assigned.center[0]) * 2 / width - 1.
            latest = self._pose_source.latest() if self._pose_cfg.adaptive_inference else None
            stable = (self.tracking_policy.stable >= self._cfg.navigation.required_valid_frames
                      and latest is not None and len(latest.poses) == 1 and pose is not None
                      and method == "primary" and self.tracking_policy.single_person)
            centered = x is not None and abs(x) <= self._cfg.tracking.center_deadband
            nav = self._cfg.navigation
            holding = pose is not None and pose.distance_m <= nav.desired_distance_m + nav.distance_tolerance_m
            distance = pose.distance_m if pose is not None else None
            steady = schedule.steady_badge(assigned.corners if pose is not None else None, width)
            if schedule.due(now, x, centered, stable, holding, latest, distance):
                options = {"retry": True} if self._pose_cfg.retry_margin and pose is not None else {}
                if self._pose_cfg.turn_margin and pose is not None and now < schedule.turn_until:
                    options.update(retry=True, turning=True)
                elif self._pose_cfg.near_margin and schedule.near and centered and steady:
                    options = {"near_sample": schedule.near_sample}
                if self._pose_source.submit(frame, self._frame_id, now, **options):
                    schedule.submitted = now
            pose_result = self._pose_source.latest()
            if pose_result is not None and (pose_result.frame_size != frame_size or
                    (self._ignore_pose_through and pose_result.frame_id <= self._ignore_pose_through)):
                pose_result = None
            target = self.target_memory.update(
                now=now, frame_size=frame_size, calibrated=calibrated, assigned_visible=bool(assigned_list),
                tag_center=None if assigned is None else (float(assigned.center[0]), float(assigned.center[1])),
                tag_pose_valid=pose is not None, pose_result=pose_result, any_tag_visible=bool(detections),
                frame_id=self._frame_id)
            schedule.feedback(pose_result, target)

        verified, unverified_reason, hold = True, "", False
        if target is not None:
            if target.identity_conflict and target.status == TargetStatus.TAG_VISIBLE_PERSON_UNCERTAIN:
            
                verified = hold = target.conflict_counted
                unverified_reason = target.reason
            elif not motion_allowed(target, self._pose_cfg.stop_on_uncertain_person):
                verified, unverified_reason = False, target.reason

        nav_input = NavInput(
            any_tag_visible=bool(detections),
            assigned_tag_visible=bool(assigned_list),
            calibrated=calibrated,
            angle_deg=pose.angle_deg if pose else None,
            distance_m=pose.distance_m if pose else None,
            note=(note if not calibrated else (rejection or "")) or "",
            target_verified=verified,
            unverified_reason=unverified_reason,
            hold_for_conflict=hold,
        )
        decision = self.policy.update(nav_input)
        tracking = None
        if self.tracking_policy is not None:
            decision, tracking = self.tracking_policy.update(
                now=now, frame_size=frame_size, assigned=assigned, pose=pose, calibrated=calibrated,
                target=target, pose_result=pose_result, decision=decision,
                tag_method=method, duplicate=len(assigned_list) > 1)
            if (tracking.state.value in ("TAG_AND_POSE_VALID","DISTANCE_HOLD")
                    and tracking.stable_frames >= self._cfg.navigation.required_valid_frames and not decision.is_stop):
                self._stable_policy = self.policy.checkpoint()
            elif (tracking.state.value == "TAG_VISIBLE_POSE_INVALID" and self._stable_policy is not None
                  and self.tracking_policy.debounce_anchor is not None
                  and now-self.tracking_policy.loss_started <= self._cfg.tracking.pose_loss_debounce_s):
                self.policy.restore(self._stable_policy)
            else:
                self._stable_policy = None
        stats = None if self._pose_source is None else self._pose_source.stats()
        completed = stats.completed if stats is not None else 0
        if self._rate_start is None:
            self._rate_start = now, self._frame_id, completed
        start, first, count = self._rate_start
        if now - start >= 1.:
            self._rates = (self._frame_id - first) / (now - start), (completed - count) / (now - start)
            self._rate_start = now, self._frame_id, completed
        return FrameResult(
            frame_size=frame_size, detections=detections, assigned=assigned,
            other_ids=sorted(d.tag_id for d in others), calibrated=calibrated,
            calibration_note=note or "", calibration=self._calibration if calibrated else None,
            pose=pose, pose_rejection=rejection, nav_input=nav_input, decision=decision,
            frame_id=self._frame_id, frame_time=now, pose_result=pose_result, target=target, tracking=tracking,
            tag_method=method, retry_box=getattr(self._detector, "retry_box", None), tag_ms=tag_ms,
            pose_mode=self._schedule.mode, pose_skipped=self._schedule.skipped,
            tag_velocity=self._schedule.velocity,
            landmark_threshold=self._pose_cfg.min_landmark_visibility,
            pose_stats=stats, tag_hz=self._rates[0], pose_hz=self._rates[1],
        )

    def process_no_frame(self) -> FrameResult:
        """Called when the camera delivers no frame: always results in a stop (and the target is lost)."""
        self._reset_observations()
        self._stable_policy = None
        nav_input = NavInput(False, False, False, note="Camera frame unavailable")
        now = time.monotonic()
        target = self.target_memory.no_frame(now) if self.target_memory is not None else None
        decision = self.policy.update(nav_input)
        tracking = None
        if self.tracking_policy is not None:
            decision, tracking = self.tracking_policy.update(now=now, frame_size=None, assigned=None,
                pose=None, calibrated=False, target=target, pose_result=None, decision=decision)
        return FrameResult(
            frame_size=None, detections=[], assigned=None, other_ids=[], calibrated=False,
            calibration_note="Camera frame unavailable", calibration=None, pose=None,
            pose_rejection=None, nav_input=nav_input, decision=decision, tracking=tracking,
            frame_id=self._frame_id, frame_time=now, target=target,
            pose_stats=None if self._pose_source is None else self._pose_source.stats(),
        )
