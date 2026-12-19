from dataclasses import replace
from math import tan
from pathlib import Path
from queue import Empty, Queue, Full
import sys
from time import monotonic
from ..contracts import TrackingObservation, bounded, number
from ..geometry import bgra_to_bgr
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
        # Phase 0.1 already counts stable frames during reassociation.
        reason = "identity conflict" + (f" {progress[0]}/{progress[1]}" if progress else "")
    elif not verified:
        reason = getattr(t, "reason", "") or "person unverified"
    elif assigned != tag_id or not result.calibrated or not number(dist) or dist <= 0 or not number(angle):
        reason = "assigned tag or metric pose invalid"
    elif not fresh:
        reason = "pose missing or stale"
    elif d.is_stop or not bounded(v, w):
        reason = d.reason or "navigation stopped"
    return TrackingObservation(assigned, assigned is not None, verified, conflict, changed, progress,
                               dist, angle, 0. if reason else v, 0. if reason else w, not reason,
                               reason or d.state.value, status, ambiguous, pose_time + max_age if fresh else 0.)


def build_pipeline(cfg, *, single_frame=False):
    root = cfg["phase0_root"]
    sys.path.insert(0, str(root / "src"))
    try:
        from trac.config import load_config, with_overrides
        from trac.calibration import CameraCalibration, load_calibration
        from trac.human_pose import build_pose_source
        from trac.pipeline import TracPipeline
        from trac.camera import WebcamSource
        from trac.target_memory import TargetObservation
    finally:
        sys.path.remove(str(root / "src"))
    if (not hasattr(TargetObservation, "identity_conflict")
            or root not in Path(sys.modules["trac"].__file__).resolve().parents):
        raise RuntimeError("Patched Phase 0.1 tracking package required")
    c = with_overrides(load_config(root / "config/trac_config.yaml"), pose_enabled=True, assigned_id=cfg["tag_id"])
    c = replace(c, navigation=replace(c.navigation, desired_distance_m=cfg["desired_distance_m"]))
    if single_frame:
        if cfg["input"] != "webots":
            raise ValueError("Stationary capture analysis requires Webots calibration")
        c = replace(c, human_pose=replace(c.human_pose, threaded=False, inference_interval_s=0.))
    if cfg["input"] == "webots":
        import numpy as np
        w, h = cfg["camera_width"], cfg["camera_height"]
        f = w / (2 * tan(cfg["camera_fov_rad"] / 2))
        k = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1.]])
        cal = CameraCalibration(k, np.zeros((1, 5)), w, h, 0.)
        c = with_overrides(c, tag_size_mm=cfg["tag_size_m"] * 1000)
    else:
        cal = load_calibration(c.calibration.path)
    c.validate()
    pipeline = TracPipeline(c, cal, pose_source=build_pose_source(c.human_pose))
    try:
        camera = WebcamSource(c.camera.index, c.camera.width, c.camera.height,
                              c.camera.disable_autofocus) if cfg["input"] == "webcam" else None
    except Exception:
        pipeline.close()
        raise
    return c, pipeline, camera


class TrackingAdapter(Worker):
    def __init__(self, cfg, frames):
        super().__init__("tracking", cfg["tracking_ttl_s"], latest=True)
        self.cfg, self.frames = cfg, frames
        self.preview = Queue(1)

    def run(self):
        c, pipeline, camera = build_pipeline(self.cfg)
        previous = None
        try:
            while not self.done.is_set():
                if camera is not None:
                    frame = camera.read()
                    stamp = monotonic()
                    if frame is None:
                        raise RuntimeError("Webcam frame unavailable")
                else:
                    try:
                        stamp, w, h, raw = self.frames.get(timeout=.1)
                    except Empty:
                        if previous is not None and monotonic() - previous >= self.ttl:
                            pipeline.process_no_frame()
                            previous = None
                        continue
                    if not 0 <= monotonic() - stamp < self.ttl:
                        pipeline.process_no_frame()
                        continue
                    frame = bgra_to_bgr(raw, w, h)
                if previous is not None and stamp - previous >= self.ttl:
                    pipeline.process_no_frame()
                previous = stamp
                result = pipeline.process(frame, stamp)
                if result.pose_stats and result.pose_stats.errors:
                    raise RuntimeError(result.pose_stats.last_error or "Pose inference error")
                obs = normalize(result, monotonic(), c.human_pose.max_pose_age_s, c.tag.assigned_id)
                self.emit(obs, stamp)
                if self.preview.empty():
                    from .preview import render
                    try:
                        self.preview.put_nowait(render(frame, result, c.navigation))
                    except Full:
                        pass
        finally:
            if camera is not None:
                camera.release()
            pipeline.close()
