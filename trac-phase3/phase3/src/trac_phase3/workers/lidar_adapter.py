"""Synthetic Phase 2 input. Only explicit samples produce observations."""
from queue import Queue, Empty
from time import monotonic
from ..worker import Worker
from ..contracts import ObstacleObservation


class LidarAdapter(Worker):
    def __init__(self, cfg, frames):
        super().__init__("lidar", cfg["lidar"]["stale_after_s"], latest=True)
        self.scans = Queue(1)

    def submit(self, distance_m, stop=False):
        if self.scans.full():
            try:
                self.scans.get_nowait()
            except Empty:
                pass
        self.scans.put_nowait((monotonic(), ObstacleObservation(stop, distance_m)))

    def run(self):
        while not self.done.is_set():
            try:
                stamp, scan = self.scans.get(timeout=.1)
            except Empty:
                continue
            self.emit(scan, stamp)
