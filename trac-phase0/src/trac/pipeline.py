from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .calibration import CameraCalibration, calibration_problem
from .config import AppConfig, HumanPoseConfig
from .detector import AprilTagDetector, TagDetection
from .human_pose import PoseResult, PoseSource, PoseStats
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
    frame_size: Optional[Tuple[int, int]]            # (width, height); None if no frame
    detections: List[TagDetection]
    assigned: Optional[TagDetection]
    other_ids: List[int]
    calibrated: bool
    calibration_note: str                            # why uncalibrated ("" when calibrated)
    calibration: Optional[CameraCalibration]
    pose: Optional[TagPose]
    pose_rejection: Optional[str]
    nav_input: NavInput
    decision: NavDecision
    # ---- Phase 0.1 (None / defaults when human-pose tracking is off) ----
    frame_id: int = 0
    frame_time: float = 0.0
    pose_result: Optional[PoseResult] = None          # newest human-pose result (may be older than the frame)
    target: Optional[TargetObservation] = None        # target status; None means tag-only Phase 0
    pose_stats: Optional[PoseStats] = None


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
        self._detector = detector or AprilTagDetector()
        self.policy = policy or NavigationPolicy(cfg.navigation)
        # Phase 0.1 is active only when a pose source is supplied; otherwise this is exactly Phase 0.
        self._pose_source = pose_source
        self._pose_cfg: HumanPoseConfig = cfg.human_pose
        self.target_memory: Optional[TargetMemory] = (
            (target_memory or TargetMemory(cfg.human_pose, stable_frames=cfg.navigation.required_valid_frames))
            if pose_source is not None else None)
        self._frame_id = 0

    @property
    def pose_enabled(self) -> bool:
        return self._pose_source is not None

    def reset(self) -> None:
        self.policy.reset()
        if self.target_memory is not None:
            self.target_memory.reset()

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
        detections = self._detector.detect(frame)
        assigned_list, others = split_detections(detections, self._cfg.tag.assigned_id)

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

        # ---- Phase 0.1: human pose + target association (optional) ----
        target: Optional[TargetObservation] = None
        pose_result: Optional[PoseResult] = None
        if self._pose_source is not None:
            self._pose_source.submit(frame, self._frame_id, now)      # never blocks long (threaded source)
            pose_result = self._pose_source.latest()
            target = self.target_memory.update(
                now=now, frame_size=frame_size, calibrated=calibrated, assigned_visible=bool(assigned_list),
                tag_center=None if assigned is None else (float(assigned.center[0]), float(assigned.center[1])),
                tag_pose_valid=pose is not None, pose_result=pose_result, any_tag_visible=bool(detections))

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
        return FrameResult(
            frame_size=frame_size, detections=detections, assigned=assigned,
            other_ids=sorted(d.tag_id for d in others), calibrated=calibrated,
            calibration_note=note or "", calibration=self._calibration if calibrated else None,
            pose=pose, pose_rejection=rejection, nav_input=nav_input, decision=decision,
            frame_id=self._frame_id, frame_time=now, pose_result=pose_result, target=target,
            pose_stats=None if self._pose_source is None else self._pose_source.stats(),
        )

    def process_no_frame(self) -> FrameResult:
        """Called when the camera delivers no frame: always results in a stop (and the target is lost)."""
        nav_input = NavInput(False, False, False, note="Camera frame unavailable")
        now = time.monotonic()
        target = self.target_memory.no_frame(now) if self.target_memory is not None else None
        return FrameResult(
            frame_size=None, detections=[], assigned=None, other_ids=[], calibrated=False,
            calibration_note="Camera frame unavailable", calibration=None, pose=None,
            pose_rejection=None, nav_input=nav_input, decision=self.policy.update(nav_input),
            frame_id=self._frame_id, frame_time=now, target=target,
            pose_stats=None if self._pose_source is None else self._pose_source.stats(),
        )
