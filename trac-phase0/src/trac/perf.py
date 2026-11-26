"""Frame-rate and timing measurement for the live loop"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


class FpsMeter:
    def __init__(self, alpha: float = 0.1):
        self._alpha = alpha
        self._last: Optional[float] = None
        self.fps = 0.0

    def tick(self, now: float) -> float:
        if self._last is not None and now > self._last:
            inst = 1.0 / (now - self._last)
            self.fps = inst if self.fps == 0.0 else (1 - self._alpha) * self.fps + self._alpha * inst
        self._last = now
        return self.fps

    def reset(self) -> None:
        self._last, self.fps = None, 0.0


@dataclass(frozen=True)
class PerfSnapshot:
    """Numbers shown on screen and written to the evaluation log."""

    camera_fps: float = 0.0
    processing_fps: float = 0.0         
    process_ms: float = 0.0            
    pose_inference_ms: float = 0.0     
    pose_completed: int = 0
    pose_dropped_busy: int = 0         
    pose_skipped_interval: int = 0
    pose_stale_frames: int = 0         


class PerfTracker:
    def __init__(self) -> None:
        self.camera = FpsMeter()
        self.processing = FpsMeter()
        self.process_ms = 0.0

    def snapshot(self, pose_stats=None, stale_frames: int = 0) -> PerfSnapshot:
        return PerfSnapshot(
            camera_fps=self.camera.fps, processing_fps=self.processing.fps, process_ms=self.process_ms,
            pose_inference_ms=getattr(pose_stats, "last_inference_ms", 0.0),
            pose_completed=getattr(pose_stats, "completed", 0),
            pose_dropped_busy=getattr(pose_stats, "dropped_busy", 0),
            pose_skipped_interval=getattr(pose_stats, "skipped_interval", 0),
            pose_stale_frames=stale_frames,
        )
