from dataclasses import replace
from pathlib import Path
from queue import Queue, Full, Empty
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



def paced_detector(detector, config, fps, upscale=False):
    primary = replace(config, fallback_enabled=False)

    class PacedDetector(detector):
        def reset(self):
            super().reset()
            self.retry_after = 0.

        def _decode(self, decoder, gray):
            if not upscale or decoder is not self._fallback:
                return super()._decode(decoder, gray)
            if self.retry_box:
                return super()._decode(self._detector, gray)
            import cv2
            enlarged = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
            tags = super()._decode(self._detector, enlarged)
            for tag in tags:
                tag.corners[:] = (tag.corners + .5) / 2 - .5
            return tags

        def detect(self, frame, frame_time=None):
            start = monotonic()
            self.deferred = start < self.retry_after
            self.cfg = primary if self.deferred else config
            results = super().detect(frame, frame_time)
            if upscale and self.method == "full retry":
                self.method = "scaled retry"
            if self.method != "missing":
                self.retry_after = 0.
            elif self.cfg.fallback_enabled and self.retry_box is None:
                end = monotonic()
                if upscale or end - start > 1. / fps:
                    self.retry_after = end + .15
            return results

    return PacedDetector(config)


webots_detector = paced_detector


class PoseRetry:
    def __init__(self, backend):
        self.backend = backend
        self.invalidate = Event()
        self.clear()

    def clear(self):
        self.gain, self.misses, self.last = 1., 0, None

    def reset(self):
        self.invalidate.set()

    def detect(self, frame, timestamp_ms):
        if self.invalidate.is_set() or self.last is not None and not 0 < timestamp_ms-self.last <= 500:
            self.invalidate.clear()
            self.clear()
        self.last = timestamp_ms
        gain = self.gain if self.misses < 2 else (1., 1.5, .6)[self.misses // 2 % 3]
        if gain != 1.:
            import cv2
            frame = cv2.convertScaleAbs(frame, alpha=gain)
        people = self.backend.detect(frame, timestamp_ms)
        if len(people) == 1:
            self.gain, self.misses = gain, 0
        elif people:
            self.clear()
        else:
            self.misses += 1
            if self.misses == 2:
                self.gain = 1.
        return people

    def close(self):
        self.backend.close()


def build_pipeline(cfg, *, single_frame=False, frames=None):
    root = cfg["phase0_root"]
    sys.path.insert(0, str(root / "src"))
    try:
        from trac.config import load_config, with_overrides
        from trac.calibration import CameraCalibration, load_calibration, calibration_problem
        from trac.human_pose import build_pose_source, create_backend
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
    pi_tracking = cfg["input"] == "picamera2" or cfg.get("pi_trial", False)
    if not single_frame and (pi_tracking or cfg["input"] == "webots" and cfg["camera_width"] >= 1920):
        detector = paced_detector(AprilTagDetector, c.tag, cfg["camera_fps"],
                                   upscale=pi_tracking and cfg["camera_width"] <= 640)
    backend = None
    if pi_tracking:
        backend = PoseRetry(create_backend(c.human_pose))
    pipeline = TracPipeline(c, cal, detector=detector, pose_source=build_pose_source(c.human_pose, backend))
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
        if self.cfg.get("input") in ("picamera2", "webots"):
            import cv2
            cv2.setNumThreads(1 if self.cfg["input"] == "picamera2" else 2)
        c, pipeline, camera = build_pipeline(self.cfg, frames=self.frames)
        self.pose_ttl = c.human_pose.max_pose_age_s
        previous, sequence = None, 0
        session = None
        retry = getattr(getattr(pipeline, "_pose_source", None), "_backend", None)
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
                if session is not None and session != sample.bridge_session:
                    pipeline.reset()
                    if isinstance(retry, PoseRetry):
                        retry.reset()
                    previous, sequence = None, 0
                if (sample.sequence <= sequence or previous is not None and stamp <= previous
                        or not 0 <= monotonic() - stamp < self.ttl):
                    missing = pipeline.process_no_frame()
                    self.emit(normalize(missing, monotonic(), c.human_pose.max_pose_age_s,
                                        c.tag.assigned_id), missing.frame_time)
                    raise RuntimeError("Old or expired camera frame")
                skipped = sample.sequence - sequence - 1 if sequence else 0
                interval = (stamp - previous)*1000 if previous is not None else 0.
                sequence = sample.sequence
                session = sample.bridge_session
                if previous is not None and stamp - previous >= self.ttl:
                    pipeline.process_no_frame()
                previous = stamp
                started = monotonic()
                result = pipeline.process(frame, stamp)
                if result.pose_stats and result.pose_stats.errors:
                    raise RuntimeError(result.pose_stats.last_error or "Pose inference error")
                obs = normalize(result, monotonic(), c.human_pose.max_pose_age_s, c.tag.assigned_id)
                if isinstance(retry, PoseRetry) and (obs.person_changed or obs.identity_conflict or obs.ambiguous
                                                    or obs.num_people > 1 or not obs.tag_visible):
                    retry.reset()
                if result.tracking and obs.reason == "Pose result expired during processing":
                    from trac.navigation import ZERO_COMMAND
                    from trac.tracking_policy import TrackingState
                    missing = pipeline.process_no_frame()
                    obs = replace(obs,events=missing.tracking.events)
                    result = replace(result, decision=replace(result.decision,command=ZERO_COMMAND,reason=obs.reason),
                                     tracking=replace(missing.tracking,state=TrackingState.TARGET_LOST_OR_AMBIGUOUS,
                                                      reason=obs.reason))
                stats = result.pose_stats
                method = result.tag_method
                deferred = method == "missing" and getattr(pipeline._detector, "deferred", False)
                if method == "missing" and c.tag.fallback_enabled and not deferred:
                    method = "local miss" if result.retry_box else "full miss"
                pose = result.pose_result
                received = sample.received
                published = monotonic()
                obs = replace(obs, frame_seq=sequence, processing_ms=(published - started) * 1000,
                              frame_gap=skipped, interval_ms=interval, decode_ms=sample.decode_ms,
                              delivery_ms=(received-stamp)*1000 if received is not None else None,
                              queue_ms=max(0.,(started-received)*1000-sample.decode_ms) if received is not None else None,
                              published=published, pose_frame=pose.frame_id if pose else None,
                              pose_submitted=pose.submitted_at if pose else None,
                              pose_capture=pose.frame_time if pose else None, pose_ready=pose.completed_at if pose else None,
                              tag_method=method, tag_ms=result.tag_ms, retry_deferred=deferred,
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
                        try:
                            self.preview.get_nowait()
                        except Empty:
                            pass
                        self.preview.put_nowait((frame, result, c.navigation))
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
