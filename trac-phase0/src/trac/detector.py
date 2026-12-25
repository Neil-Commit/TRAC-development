"""AprilTag detection (DICT_APRILTAG_36h11)"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import time
import cv2
import numpy as np
from .config import TagConfig


@dataclass(frozen=True, eq=False)
class TagDetection:
    tag_id: int
    corners: np.ndarray  

    @property
    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)


class AprilTagDetector:
    def __init__(self, cfg: TagConfig = TagConfig()) -> None:
        if not hasattr(cv2.aruco, "ArucoDetector"):
            raise RuntimeError(
                f"OpenCV {cv2.__version__} is too old: ArucoDetector needs OpenCV >= 4.7"
            )
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        self.cfg = cfg
        modes = {"apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
                 "subpix": cv2.aruco.CORNER_REFINE_SUBPIX, "none": cv2.aruco.CORNER_REFINE_NONE}
        params.cornerRefinementMethod = modes[cfg.refinement]
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)
        params.cornerRefinementMethod = modes["subpix" if cfg.refinement == "apriltag" else "apriltag"]
        self._fallback = cv2.aruco.ArucoDetector(dictionary, params)
        self.reset()

    def reset(self):
        self._last = None
        self.method = "missing"
        self.retry_box = None

    @staticmethod
    def _decode(detector, gray):
        corners, ids, _rejected = detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return []
        return [
            TagDetection(int(tag_id), np.asarray(c, dtype=np.float32).reshape(4, 2))
            for tag_id, c in zip(ids.flatten(), corners)
        ]

    def _region(self, shape, stamp):
        if self._last is None:
            return None
        previous, size, center, side, shift = self._last
        if size != shape or not 0 < stamp - previous <= self.cfg.roi_expiry_s:
            self.reset()
            return None
        x, y = center + shift
        radius = max(48, int(side * self.cfg.roi_padding_factor))
        if radius > min(shape) / 3:
            return None
        return (max(0, int(x) - radius), max(0, int(y) - radius),
                min(shape[1], int(x) + radius), min(shape[0], int(y) + radius))

    def detect(self, frame: np.ndarray, frame_time=None) -> List[TagDetection]:
        stamp = time.monotonic() if frame_time is None else frame_time
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        results = self._decode(self._detector, gray)
        assigned = [tag for tag in results if tag.tag_id == self.cfg.assigned_id]
        self.retry_box = None
        self.method = "primary"
        if not assigned and self.cfg.fallback_enabled:
            self.retry_box = self._region(gray.shape, stamp)
            if self.retry_box:
                x, y, right, bottom = self.retry_box
                crop = cv2.resize(gray[y:bottom, x:right], None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
                retry = self._decode(self._fallback, crop)
                # Undo OpenCV's pixel-center resize mapping before range estimation.
                for tag in retry:
                    tag.corners[:] = (tag.corners + .5) / 2 - .5 + (x, y)
                self.method = "local retry"
            else:
                retry = self._decode(self._fallback, gray)
                self.method = "full retry"
            assigned = [tag for tag in retry if tag.tag_id == self.cfg.assigned_id]
            results.extend(assigned)
        if len(assigned) == 1:
            tag = assigned[0]
            side = float(np.ptp(tag.corners, axis=0).max())
            shift = np.zeros(2)
            if (self._last is not None and self._last[1] == gray.shape
                    and 0 < stamp - self._last[0] <= self.cfg.roi_expiry_s):
                shift = np.clip(tag.center - self._last[2], -side, side)
            self._last = stamp, gray.shape, tag.center, side, shift
        elif assigned:
            self.reset()
            self.method = "ambiguous"
        else:
            self.method = "missing"
        return results
