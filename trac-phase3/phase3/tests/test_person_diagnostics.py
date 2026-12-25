from time import monotonic, sleep
from threading import Event

import numpy as np
import pytest

from trac_phase3.vision.backend import ANCHORS, PersonDetector, PersonRegion
from trac_phase3.vision.person_diagnostics import Association, PersonDiagnostics, render


PERSON = PersonRegion((60., 60.), 30., .8)
TAG = ((61., 78.),)


def test_requires_four_recent_distinct_tag_observations_and_resets_on_loss():
    target = Association()
    for index in range(1, 4):
        status, progress = target.update([PERSON], TAG, index, 1. + .2 * index)
        assert (status, progress) == ("Confirming tag wearer", index)
    assert target.update([PERSON], TAG, 3, 1.7) == ("Repeated or out-of-order frame", 0)
    assert target.update([PERSON], TAG, 4, 1.8) == ("Tag and person matched", 4)
    assert target.update([PERSON], (), 5, 2.) == ("Assigned tag missing", 0)
    assert target.update([PERSON], TAG, 6, 2.2) == ("Confirming tag wearer", 1)
    assert target.update([PERSON], TAG, 7, 3.) == ("Confirming tag wearer", 1)


def test_rejects_competing_regions_duplicate_tags_and_nonmatching_regions():
    target = Association()
    other = PersonRegion((63., 61.), 28., .9)
    far = PersonRegion((200., 120.), 24., .9)
    assert target.update([PERSON, other], TAG, 1, 1.) == ("Ambiguous tag ownership", 0)
    assert target.update([PERSON], TAG * 2, 2, 1.1) == ("Ambiguous tag ownership", 0)
    assert target.update([far], TAG, 3, 1.2) == ("Tag outside detected upper-body regions", 0)
    assert target.update([], TAG, 4, 1.3) == ("No person detected", 0)
    assert target.update([PERSON, far], TAG, 5, 1.4) == ("Confirming tag wearer", 1)
    assert target.update([far], ((205., 130.),), 6, 1.5) == ("Confirming tag wearer", 1)


def test_decodes_native_coordinates_and_keeps_separate_regions():
    logits = np.full((1, len(ANCHORS), 1), -20, dtype=np.float32)
    rows = np.zeros((1, len(ANCHORS), 12), dtype=np.float32)
    for index in (0, 1, 30):
        logits[0, index, 0] = 4 - index * .02
        rows[0, index, 2:4] = (12, 12)
        rows[0, index, 8:12] = (4, 8, 4, 24)
    regions = PersonDetector.decode((rows, logits), (0, 4), (.5, .5))
    assert len(regions) == 2
    assert regions[0].center == (16., 16.)
    assert regions[0].radius == 32.
    assert regions[0].score > .9
    with pytest.raises(ValueError, match="Unexpected person detector output"):
        PersonDetector.decode((rows,), (0, 0), (1, 1))


def wait_for(fn):
    deadline = monotonic() + 2.
    while monotonic() < deadline:
        value = fn()
        if value:
            return value
        sleep(.01)
    raise AssertionError("Timed out waiting for diagnostics")


def test_uses_latest_frame_and_never_processes_expired_input():
    entered, resume = Event(), Event()
    image = np.zeros((100, 150, 3), dtype=np.uint8)
    seen = []

    class SlowDetector:
        def detect(self, frame):
            seen.append(frame)
            entered.set()
            assert resume.wait(2)
            return [PERSON]

    worker = PersonDiagnostics(None, lambda _: SlowDetector())
    try:
        captured = monotonic() - .1
        worker.submit(image, captured - 5., 1, TAG, "BASELINE")
        worker.submit(image, captured, 2, TAG, "BASELINE")
        assert entered.wait(2)
        worker.submit(image, captured + .01, 3, TAG, "BASELINE")
        worker.submit(image, captured + .02, 4, TAG, "BASELINE")
        resume.set()
        result = wait_for(lambda: worker.latest[0] if worker.latest[0] and worker.latest[0].sequence == 4 else None)
        assert len(seen) == 2
        assert result.baseline_status == "BASELINE"
        assert result.progress == 2
        assert render(result).startswith(b"P6")
    finally:
        resume.set()
        worker.close()


def test_model_failure_is_reported_only_in_diagnostics():
    def fail(_):
        raise ValueError("Model unavailable")

    worker = PersonDiagnostics(None, fail)
    try:
        worker.submit(np.zeros((2, 2, 3), dtype=np.uint8), monotonic(), 1, (), "BASELINE")
        assert wait_for(lambda: worker.latest[1]) == "Model unavailable"
        assert worker.latest[0] is None
    finally:
        worker.close()
