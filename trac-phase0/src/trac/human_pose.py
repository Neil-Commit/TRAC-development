from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np

from .config import HumanPoseConfig

# mediaPipe's 33-landmark order
LANDMARK_NAMES: Tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
)
SHOULDERS = ("left_shoulder", "right_shoulder")
HIPS = ("left_hip", "right_hip")
TORSO_LANDMARKS = SHOULDERS + HIPS
# light body outline used for drawing
SKELETON: Tuple[Tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
)


class PoseBackendUnavailable(RuntimeError):
    """The selected pose backend cannot be used (message is user-facing and actionable)."""


@dataclass(frozen=True)
class Landmark:
    x: float           
    y: float
    visibility: float  


@dataclass(frozen=True, eq=False)
class PersonPose:
    landmarks: Mapping[str, Landmark]

    def visible(self, name: str, min_visibility: float) -> Optional[Landmark]:
        lm = self.landmarks.get(name)
        return lm if lm is not None and lm.visibility >= min_visibility else None

    @property
    def confidence(self) -> float:
        vals = [self.landmarks[n].visibility for n in TORSO_LANDMARKS if n in self.landmarks]
        return sum(vals) / len(vals) if vals else 0.0

    def bbox(self, min_visibility: float) -> Optional[Tuple[float, float, float, float]]:
        pts = [(lm.x, lm.y) for lm in self.landmarks.values() if lm.visibility >= min_visibility]
        if not pts:
            return None
        xs, ys = zip(*pts)
        return (min(xs), min(ys), max(xs), max(ys))

    def center(self, min_visibility: float) -> Optional[Tuple[float, float]]:
        pts = [(lm.x, lm.y) for n in TORSO_LANDMARKS if (lm := self.visible(n, min_visibility)) is not None]
        if pts:
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
        box = self.bbox(min_visibility)
        return None if box is None else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    def translated(self, dx: float, dy: float) -> "PersonPose":
        return PersonPose({n: Landmark(lm.x + dx, lm.y + dy, lm.visibility) for n, lm in self.landmarks.items()})

    def scaled(self, sx: float, sy: float) -> "PersonPose":
        return PersonPose({n: Landmark(lm.x * sx, lm.y * sy, lm.visibility) for n, lm in self.landmarks.items()})


@dataclass(frozen=True, eq=False)
class PoseResult:

    poses: Tuple[PersonPose, ...]
    frame_id: int
    frame_time: float
    frame_size: Tuple[int, int]        # (width, height) of the frame 
    inference_ms: float


class PoseBackend(Protocol):
    name: str

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[PersonPose]:
        """Detect people in a BGR frame; coordinates are pixels of THIS frame."""

    def close(self) -> None: ...


# ----------------------------------------------------------------------------- MediaPipe
def poses_from_mediapipe(pose_landmarks: Sequence[Sequence[object]], width: int, height: int) -> List[PersonPose]:

    people: List[PersonPose] = []
    for lms in pose_landmarks:
        out: Dict[str, Landmark] = {}
        for name, lm in zip(LANDMARK_NAMES, lms):
            x, y = getattr(lm, "x", None), getattr(lm, "y", None)
            if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                continue
            vis = getattr(lm, "visibility", None)
            if vis is None:
                vis = getattr(lm, "presence", None)
            out[name] = Landmark(float(x) * width, float(y) * height, 1.0 if vis is None else float(vis))
        if out:
            people.append(PersonPose(out))
    return people


class MediaPipePoseBackend:

    name = "mediapipe"

    def __init__(self, cfg: HumanPoseConfig):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise PoseBackendUnavailable(
                "MediaPipe is not installed. In a fresh virtual environment run: "
                "pip install -r requirements-pose.txt") from exc
        except OSError as exc:  # e.g. PortAudio missing, which MediaPipe imports
            raise PoseBackendUnavailable(
                f"MediaPipe could not be loaded ({exc}). On Raspberry Pi OS / Debian try: "
                "sudo apt install libportaudio2") from exc
        model = cfg.model_file
        if not model.is_file():
            raise PoseBackendUnavailable(
                f"Pose model not found: {model}. Download it with: python -m trac.download_pose_model")
        try:
            vision = mp.tasks.vision
            options = vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=cfg.max_people,
                min_pose_detection_confidence=cfg.min_pose_confidence,
                min_pose_presence_confidence=cfg.min_pose_confidence,
                min_tracking_confidence=cfg.min_pose_confidence,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            raise PoseBackendUnavailable(f"MediaPipe could not load the pose model {model}: {exc}") from exc
        self._mp = mp
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[PersonPose]:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        self._last_ts = max(self._last_ts + 1, int(timestamp_ms))      # VIDEO mode needs increasing timestamps
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._last_ts)
        return poses_from_mediapipe(result.pose_landmarks, w, h)

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


def create_backend(cfg: HumanPoseConfig) -> PoseBackend:
    """Build the configured backend or raise PoseBackendUnavailable (never anything else)."""
    if cfg.backend == "mediapipe":
        return MediaPipePoseBackend(cfg)
    raise PoseBackendUnavailable(f"Unknown pose backend: {cfg.backend!r}")


# --------------------------------------------------------------------------------- sources
@dataclass
class PoseStats:
    submitted: int = 0           
    skipped_interval: int = 0     
    dropped_busy: int = 0         
    completed: int = 0           
    errors: int = 0
    last_error: str = ""
    last_inference_ms: float = 0.0
    avg_inference_ms: float = 0.0


class PoseSource(Protocol):
    def submit(self, frame: np.ndarray, frame_id: int, frame_time: float) -> bool: ...
    def latest(self) -> Optional[PoseResult]: ...
    def stats(self) -> PoseStats: ...
    def close(self) -> None: ...


class _SourceBase:
    def __init__(self, backend: PoseBackend, cfg: HumanPoseConfig):
        self._backend = backend
        self._interval = cfg.inference_interval_s
        self._max_side = cfg.inference_max_side_px
        self._max_people = cfg.max_people
        self._stats = PoseStats()
        self._lock = threading.Lock()
        self._latest: Optional[PoseResult] = None
        self._last_due: Optional[float] = None

    def _due(self, frame_time: float) -> bool:
        return self._last_due is None or frame_time - self._last_due >= self._interval - 1e-9

    def _infer(self, frame: np.ndarray, frame_id: int, frame_time: float) -> PoseResult:
        h, w = frame.shape[:2]
        small, sx, sy = frame, 1.0, 1.0
        if self._max_side and max(h, w) > self._max_side:
            k = self._max_side / max(h, w)
            small = cv2.resize(frame, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
            sx, sy = w / small.shape[1], h / small.shape[0]
        t0 = time.perf_counter()
        poses = self._backend.detect(small, int(frame_time * 1000))
        ms = (time.perf_counter() - t0) * 1000.0
        if sx != 1.0 or sy != 1.0:
            poses = [p.scaled(sx, sy) for p in poses]
        return PoseResult(tuple(poses[: self._max_people]), frame_id, frame_time, (w, h), ms)

    def _publish(self, result: PoseResult) -> None:
        with self._lock:
            self._latest = result
            st = self._stats
            st.completed += 1
            st.last_inference_ms = result.inference_ms
            st.avg_inference_ms = (result.inference_ms if st.completed == 1
                                   else 0.8 * st.avg_inference_ms + 0.2 * result.inference_ms)

    def _fail(self, exc: Exception) -> None:
        with self._lock:
            self._stats.errors += 1
            self._stats.last_error = f"{type(exc).__name__}: {exc}"

    def latest(self) -> Optional[PoseResult]:
        with self._lock:
            return self._latest

    def stats(self) -> PoseStats:
        with self._lock:
            return replace(self._stats)

    def close(self) -> None:
        self._backend.close()


class SyncPoseSource(_SourceBase):
    """Runs inference inline on due frames"""

    def submit(self, frame: np.ndarray, frame_id: int, frame_time: float) -> bool:
        self._stats.submitted += 1
        if not self._due(frame_time):
            self._stats.skipped_interval += 1
            return False
        self._last_due = frame_time
        try:
            self._publish(self._infer(frame, frame_id, frame_time))
        except Exception as exc:
            self._fail(exc)
            return False
        return True


class ThreadedPoseSource(_SourceBase):

    def __init__(self, backend: PoseBackend, cfg: HumanPoseConfig):
        super().__init__(backend, cfg)
        self._cond = threading.Condition()
        self._pending: Optional[Tuple[np.ndarray, int, float]] = None
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="pose-inference", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, frame_id: int, frame_time: float) -> bool:
        self._stats.submitted += 1
        if not self._due(frame_time):
            self._stats.skipped_interval += 1
            return False
        self._last_due = frame_time
        with self._cond:
            if self._pending is not None:
                self._stats.dropped_busy += 1
            self._pending = (frame.copy(), frame_id, frame_time)
            self._cond.notify()
        return True

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                frame, frame_id, frame_time = self._pending
                self._pending = None
            try:
                self._publish(self._infer(frame, frame_id, frame_time))
            except Exception as exc:
                self._fail(exc)

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        super().close()


def build_pose_source(cfg: HumanPoseConfig, backend: Optional[PoseBackend] = None) -> PoseSource:
    """Create the configured pose source. Raises PoseBackendUnavailable if the backend cannot be used."""
    backend = backend or create_backend(cfg)
    return ThreadedPoseSource(backend, cfg) if cfg.threaded else SyncPoseSource(backend, cfg)
