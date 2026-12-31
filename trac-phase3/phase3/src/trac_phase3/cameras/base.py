from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread
from typing import Protocol


@dataclass(frozen=True)
class Frame:
    image: object
    sequence: int
    captured: float
    calibration: str
    capture_pose: tuple[float, float, float] | None = None
    bridge_session: int = 0
    received: float | None = None
    decode_ms: float = 0.


class CameraSource(Protocol):
    def open(self) -> None: ...
    def read_latest(self, timeout_s: float) -> Frame | None: ...
    def close(self) -> None: ...


class LatestCamera:
    """The capture thread owns the device. Never queue old images behind inference."""

    def __init__(self):
        self.frames = Queue(1)
        self.done = Event()
        self.error = None

    def open(self):
        self.thread = Thread(target=self._run, name="camera", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.start_device()
            seq = 0
            while not self.done.is_set():
                seq += 1
                frame = self.capture(seq)
                try:
                    self.frames.get_nowait()
                except Empty:
                    pass
                self.frames.put_nowait(frame)
        except Exception as exc:
            self.error = exc
        finally:
            self.stop_device()

    def read_latest(self, timeout_s):
        try:
            frame = self.frames.get(timeout=timeout_s)
        except Empty:
            frame = None
        if self.error:
            raise RuntimeError(f"Camera failed: {self.error}") from self.error
        return frame

    def close(self):
        self.done.set()
        self.thread.join(1)
        if self.thread.is_alive():
            raise RuntimeError("Camera shutdown timed out")
