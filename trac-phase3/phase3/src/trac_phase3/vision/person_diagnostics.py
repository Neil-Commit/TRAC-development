"""AprilTag association in a separate diagnostic thread. No control events are emitted."""
from dataclasses import dataclass
from math import hypot
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np

from .backend import PersonDetector, PersonRegion


MAX_AGE_S = .6
STABLE_FRAMES = 4


@dataclass(frozen=True)
class Comparison:
    frame: np.ndarray
    captured: float
    sequence: int
    tags: tuple[tuple[float, float], ...]
    regions: tuple[PersonRegion, ...]
    baseline_status: str
    candidate_status: str
    progress: int
    inference_ms: float


class Association:
    """Count successive observations of a unique current tag wearer."""
    def __init__(self):
        self.sequence = 0
        self.captured = -1.
        self.previous = None
        self.progress = 0

    def update(self, regions, tags, sequence, captured):
        if sequence <= self.sequence or captured <= self.captured:
            return "Repeated or out-of-order frame", 0
        if captured - self.captured >= MAX_AGE_S:
            self.previous = None
            self.progress = 0
        self.sequence, self.captured = sequence, captured
        owners = [region for region in regions if len(tags) == 1 and
                  hypot(tags[0][0] - region.center[0], tags[0][1] - region.center[1]) <= region.radius]
        if len(owners) != 1:
            self.previous = None
            self.progress = 0
            if not tags:
                return "Assigned tag missing", 0
            if len(tags) > 1 or len(owners) > 1:
                return "Ambiguous tag ownership", 0
            return ("Tag outside detected upper-body regions" if regions else "No person detected"), 0
        owner = owners[0]
        previous = self.previous
        nearby = (previous is not None
                  and hypot(owner.center[0] - previous.center[0], owner.center[1] - previous.center[1])
                  <= min(owner.radius, previous.radius) * .5)
        self.progress = min(self.progress + 1, STABLE_FRAMES) if nearby else 1
        self.previous = owner
        return ("Tag and person matched" if self.progress == STABLE_FRAMES else "Confirming tag wearer"), self.progress


class PersonDiagnostics:
    def __init__(self, model, factory=PersonDetector):
        self.frames = Queue(1)
        self.done = Event()
        self.latest = None, ""
        self.thread = Thread(target=self._run, args=(model, factory), daemon=True, name="person-diagnostics")
        self.thread.start()

    def submit(self, frame, captured, sequence, tags, baseline_status):
        sample = frame, captured, sequence, tags, baseline_status
        try:
            self.frames.put_nowait(sample)
        except Full:
            try:
                self.frames.get_nowait()
            except Empty:
                pass
            self.frames.put_nowait(sample)

    def close(self):
        self.done.set()
        self.thread.join(.25)

    def _run(self, model, factory):
        detector = None
        association = Association()
        try:
            while not self.done.is_set():
                try:
                    frame, captured, sequence, tags, baseline = self.frames.get(timeout=.1)
                except Empty:
                    continue
                if not 0 <= monotonic() - captured < MAX_AGE_S:
                    continue
                if detector is None:
                    detector = factory(model)
                start = monotonic()
                regions = tuple(detector.detect(frame))
                elapsed = (monotonic() - start) * 1000
                if not self.done.is_set() and monotonic() - captured < MAX_AGE_S:
                    status, progress = association.update(regions, tags, sequence, captured)
                    self.latest = Comparison(frame, captured, sequence, tags, regions, baseline,
                                             status, progress, elapsed), ""
        except Exception as exc:
            self.latest = None, str(exc)[:240] or type(exc).__name__


def render(result):
    frame = result.frame
    scale = min(1., 800 / frame.shape[1], 395 / frame.shape[0])
    image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for item in result.regions:
        x, y = (round(n * scale) for n in item.center)
        cv2.circle(image, (x, y), max(1, round(item.radius * scale)), (50, 230, 240), 2)
        cv2.putText(image, f"{item.score:.2f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (50, 230, 240), 1, cv2.LINE_AA)
    for tag in result.tags:
        cv2.drawMarker(image, tuple(round(n * scale) for n in tag), (50, 250, 50),
                       cv2.MARKER_CROSS, 16, 2)
    return cv2.imencode(".ppm", image)[1].tobytes()
