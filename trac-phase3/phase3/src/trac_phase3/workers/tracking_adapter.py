from dataclasses import replace
from pathlib import Path
from queue import Queue, Full
import sys
from time import monotonic
from threading import Event
from ..contracts import TrackingObservation, bounded, number
from ..worker import Worker


def normalize(result, now: float, max_age: float, tag_id: int) -> TrackingObservation:
    """Convert a Phase 0.1 frame result to the supervisor's movement input."""
    t, d = result.target, result.decision
    status = getattr(t, "status", "MISSING")
    status = getattr(status, "value", status)
    conflict, changed = getattr(t, "identity_conflict", False), getattr(t, "person_changed", False)
    ambiguous, progress = getattr(t, "ambiguous", False), getattr(t, "conflict_progress", None)
    age = getattr(t, "pose_age_s", None)
    pose_time = getattr(result.pose_result, "frame_time", None)
    stamp = result.frame_time
    fresh = (number(age) and 0 <= age <= max_age and number(pose_time)
             and 0 <= pose_time <= stamp <= now < pose_time + max_age)
    verified = (status == "TAG_VERIFIED" and not (conflict or changed or ambiguous)
                and result.nav_input.target_verified)
    assigned = getattr(result.assigned, "tag_id", None)
    dist, angle = getattr(result.pose, "distance_m", None), getattr(result.pose, "angle_deg", None)
    v, w = d.command.linear_mps, d.command.angular_rps
    reason = ""
    if conflict or changed:
        reason = "identity conflict" + (f" {progress[0]}/{progress[1]}" if progress else "")
    elif not verified:
        reason = getattr(t, "reason", "") or "person unverified"
    elif assigned != tag_id or not result.calibrated or not number(dist) or dist <= 0 or not number(angle):
        reason = "assigned tag or metric pose invalid"
    elif not fresh:
        reason = "pose missing or stale"
    elif d.is_stop or not bounded(v, w):
        reason = d.reason or "navigation stopped"
    observation = TrackingObservation(assigned, assigned is not None, verified, conflict, changed, progress,
                               dist, angle, 0. if reason else v, 0. if reason else w, not reason,
                               reason or d.state.value, status, ambiguous, pose_time + max_age if fresh else 0.)
    tracking = getattr(result, "tracking", None)
    if tracking is None:
        return observation
    search = tracking.state.value == "TAG_LOST_POSE_REACQUIRE"
    valid = fresh and not d.is_stop and (verified or search)
    expired = not fresh and tracking.pose_available
    return replace(observation, valid=valid,
                   reason="Pose result expired during processing" if expired else d.reason,
                   suggested_forward_mps=d.command.linear_mps if valid else 0.,
                   suggested_turn_rps=d.command.angular_rps if valid else 0.,
                   tracking_state="TARGET_LOST_OR_AMBIGUOUS" if expired else tracking.state.value, reference_tag_id=tag_id,
                   reacquire_authorized=search and valid, reacquire_expires=tracking.reacquire_expires,
                   person_visible=t.person_visible, num_people=t.num_people,
                   ambiguous=ambiguous or tracking.ambiguous, association_confidence=tracking.confidence,
                   tag_center_x=float(result.assigned.center[0]) if result.assigned else None,
                   center_error=tracking.center_error, center_deadband=tracking.center_deadband,
                   turn_threshold=tracking.turn_threshold, events=tracking.events)



def webots_detector(detector, config, fps):
    primary = replace(config, fallback_enabled=False)

    class WebotsDetector(detector):
        def reset(self):
            super().reset()
            self.retry_after = 0.

        def detect(self, frame, frame_time=None):
            start = monotonic()
            self.cfg = primary if start < self.retry_after else config
            results = super().detect(frame, frame_time)
            if self.method != "missing":
                self.retry_after = 0.
            elif self.cfg.fallback_enabled and self.retry_box is None:
                end = monotonic()
                if end - start > 1. / fps:
                    self.retry_after = end + .15
            return results

    return WebotsDetector(config)


def build_pipeline(cfg, *, single_frame=False, frames=None):
    root = cfg["phase0_root"]
    sys.path.insert(0, str(root / "src"))
    try:
        from trac.config import load_config, with_overrides
        from trac.calibration import CameraCalibration, load_calibration, calibration_problem
        from trac.human_pose import build_pose_source
        from trac.pipeline import TracPipeline
        from trac.detector import AprilTagDetector
        from trac.camera import WebcamSource
        from trac.target_memory import TargetObservation
    finally:
        sys.path.remove(str(root / "src"))
    if (not hasattr(TargetObservation, "identity_conflict")
            or root not in Path(sys.modules["trac"].__file__).resolve().parents):
        raise RuntimeError("Patched Phase 0.1 tracking package required")
    c = with_overrides(load_config(root / "config/trac_config.yaml"), pose_enabled=True, assigned_id=cfg["tag_id"])
    c = replace(c, navigation=replace(c.navigation, desired_distance_m=cfg["desired_distance_m"]))
    if cfg.get("pose_settings"):
        c = replace(c, human_pose=replace(c.human_pose, **cfg["pose_settings"]))
    if single_frame:
        if cfg["input"] != "webots":
            raise ValueError("Stationary capture analysis requires Webots calibration")
        c = replace(c, human_pose=replace(c.human_pose, threaded=False, inference_interval_s=0.,
                                         adaptive_inference=False))
    if cfg["input"] == "webots":
        from ..cameras.webots import WebotsCamera, calibration
        c = replace(c, navigation=replace(c.navigation, distance_tolerance_m=cfg.get("distance_tolerance_m", 0.)))
        cal = calibration(cfg, CameraCalibration)
        c = with_overrides(c, tag_size_mm=cfg["tag_size_m"] * 1000)
        camera = WebotsCamera(frames)
    elif cfg["input"] == "picamera2":
        from ..cameras.picamera2 import PiCamera
        camera = PiCamera(cfg)
        cal = load_calibration(cfg["pi_calibration"])
        if cal.pattern.get("lens_position") != cfg["lens_position"]:
            raise ValueError("Recalibrate the Pi camera at this focus setting")
        problem = calibration_problem(cal, camera.size, c.calibration.max_rms_error_px)
        if problem:
            raise ValueError(problem)
        c = replace(c, human_pose=replace(c.human_pose, **cfg["pose_settings"]))
    else:
        from ..cameras.webcam import Webcam
        camera = Webcam(c, WebcamSource)
        cal = load_calibration(c.calibration.path)
    c.validate()
    detector = None
    if cfg["input"] == "webots" and not single_frame and cfg["camera_width"] >= 1920:
        detector = webots_detector(AprilTagDetector, c.tag, cfg["camera_fps"])
    pipeline = TracPipeline(c, cal, detector=detector, pose_source=build_pose_source(c.human_pose))
    return c, pipeline, camera


class TrackingAdapter(Worker):
    def __init__(self, cfg, frames):
        super().__init__("tracking", cfg["tracking_ttl_s"], latest=True)
        self.cfg, self.frames = cfg, frames
        self.preview = Queue(1) if cfg.get("preview", True) else None
        self.person_diagnostics = None
        self.preview_enabled = Event()
        if self.preview is not None:
            self.preview_enabled.set()

    def run(self):
        c, pipeline, camera = build_pipeline(self.cfg, frames=self.frames)
        self.pose_ttl = c.human_pose.max_pose_age_s
        previous, sequence = None, 0
        session = None
        last_preview = 0.
        camera.open()
        try:
            if self.preview is not None and "person_detector_model" in self.cfg:
                from ..vision.person_diagnostics import PersonDiagnostics
                self.person_diagnostics = PersonDiagnostics(self.cfg["person_detector_model"])
            while not self.done.is_set():
                sample = camera.read_latest(.1)
                if sample is None:
                    if previous is not None and monotonic() - previous >= self.ttl:
                        missing = pipeline.process_no_frame()
                        self.emit(normalize(missing, monotonic(), c.human_pose.max_pose_age_s,
                                            c.tag.assigned_id), missing.frame_time)
                        previous = None
                    continue
                frame, stamp = sample.image, sample.captured
                if sample.sequence <= sequence or not 0 <= monotonic() - stamp < self.ttl:
                    missing = pipeline.process_no_frame()
                    self.emit(normalize(missing, monotonic(), c.human_pose.max_pose_age_s,
                                        c.tag.assigned_id), missing.frame_time)
                    raise RuntimeError("Old or expired camera frame")
                sequence = sample.sequence
                if session is not None and session != sample.bridge_session:
                    pipeline.reset()
                session = sample.bridge_session
                if previous is not None and stamp - previous >= self.ttl:
                    pipeline.process_no_frame()
                previous = stamp
                started = monotonic()
                result = pipeline.process(frame, stamp)
                if result.pose_stats and result.pose_stats.errors:
                    raise RuntimeError(result.pose_stats.last_error or "Pose inference error")
                obs = normalize(result, monotonic(), c.human_pose.max_pose_age_s, c.tag.assigned_id)
                if result.tracking and obs.reason == "Pose result expired during processing":
                    from trac.navigation import ZERO_COMMAND
                    from trac.tracking_policy import TrackingState
                    missing = pipeline.process_no_frame()
                    obs = replace(obs,events=missing.tracking.events)
                    result = replace(result, decision=replace(result.decision,command=ZERO_COMMAND,reason=obs.reason),
                                     tracking=replace(missing.tracking,state=TrackingState.TARGET_LOST_OR_AMBIGUOUS,
                                                      reason=obs.reason))
                stats = result.pose_stats
                obs = replace(obs, frame_seq=sequence, processing_ms=(monotonic() - started) * 1000,
                              capture_pose=sample.capture_pose, bridge_session=sample.bridge_session,
                              stable_tag_pose=bool(result.tracking and obs.person_verified and obs.valid
                                                   and result.tracking.stable_frames >= c.navigation.required_valid_frames),
                              pose_ms=stats.last_inference_ms if stats else 0.,
                              pose_completed=stats.completed if stats else 0,
                              pose_dropped=stats.dropped_busy if stats else 0)
                self.emit(obs, stamp)
                if self.preview_enabled.is_set() and monotonic() - last_preview >= .2:
                    last_preview = monotonic()
                    try:
                        self.preview.put_nowait((frame, result, c.navigation))
                    except Full:
                        pass
                    if self.person_diagnostics is not None:
                        tags = tuple(tuple(map(float, tag.center)) for tag in result.detections
                                     if tag.tag_id == c.tag.assigned_id)
                        self.person_diagnostics.submit(frame, stamp, sequence, tags, obs.status)
        finally:
            if self.person_diagnostics is not None:
                self.person_diagnostics.close()
                self.person_diagnostics = None
            try:
                camera.close()
            finally:
                pipeline.close()
