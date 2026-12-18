import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trac_phase3.arbiter import Arbiter, Intent, Tracking
from trac_phase3.geometry import differential_wheel_speeds
from trac_phase3.geometry import bgra_to_bgr
from trac_phase3.service import tracking_event


def ready_arbiter():
    a = Arbiter(0.5)
    a.worker_health(True)
    a.update_tracking(Tracking(10.0, 0.2, 0.1, True))
    return a


def test_starts_stopped_and_follow_needs_valid_track():
    a = Arbiter()
    a.worker_health(True)
    assert a.decision(10).forward_mps == 0
    a.intent(Intent.FOLLOW)
    assert a.decision(10).forward_mps == 0
    a.update_tracking(Tracking(10, 0.2, 0, True))
    assert a.decision(10).forward_mps == 0.2


def test_stop_stale_uncertain_and_worker_restart_zero():
    a = ready_arbiter()
    a.intent(Intent.FOLLOW)
    assert a.decision(10).forward_mps > 0
    a.intent(Intent.STOP)
    assert a.decision(10).forward_mps == 0
    a.intent(Intent.FOLLOW)
    assert a.decision(10.6).forward_mps == 0
    a.update_tracking(Tracking(10.6, 0.2, 0, False, "person association uncertain"))
    assert a.decision(10.6).forward_mps == 0
    a.update_tracking(Tracking(10.6, 0.2, 0, True))
    a.worker_restarted()
    assert a.decision(10.6).forward_mps == 0


def test_diff_drive_conversion_and_bad_geometry():
    left, right = differential_wheel_speeds(0.2, 0.0, 0.1, 0.48)
    assert left == right == 2.0
    left, right = differential_wheel_speeds(0, 1.0, 0.1, 0.48)
    assert left == -2.4 and right == 2.4
    try:
        differential_wheel_speeds(0, 0, 0, 0.48)
    except ValueError:
        pass
    else:
        raise AssertionError("zero radius must be rejected")


def test_webots_bgra_frame_conversion():
    import numpy as np
    bgra = bytes([10, 20, 30, 255] * (4 * 3))
    bgr = bgra_to_bgr(bgra, 4, 3)
    assert bgr.shape == (3, 4, 3)
    assert bgr.flags.c_contiguous
    assert tuple(int(x) for x in bgr[0, 0]) == (10, 20, 30)
    try:
        bgra_to_bgr(bgra[:-1], 4, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated frame must be rejected")


def verified_frame():
    return SimpleNamespace(
        target=SimpleNamespace(status="TAG_VERIFIED", identity_conflict=False,
                               person_changed=False, conflict_progress=None, ambiguous=False,
                               pose_age_s=0.1, reason=""),
        pose_result=SimpleNamespace(frame_time=9.9),
        assigned=object(), pose=object(), calibrated=True, calibration_note="", pose_rejection=None,
        decision=SimpleNamespace(is_stop=False, reason="navigation stop", state=SimpleNamespace(value="FOLLOW"),
                                 command=SimpleNamespace(linear_mps=0.2, angular_rps=0.1)),
        nav_input=SimpleNamespace(target_verified=True),
    )


@pytest.mark.parametrize(("field", "value"), [
    ("target", None),
    ("target.status", "PERSON_PREDICTED"),
    ("target.status", "TAG_VISIBLE_PERSON_UNCERTAIN"),
    ("target.status", "TARGET_LOST"),
    ("target.ambiguous", True),
    ("target.person_changed", True),
    ("pose_result", None),
    ("target.pose_age_s", None),
    ("target.pose_age_s", 0.51),
    ("pose_result.frame_time", 9.49),
    ("pose_result.frame_time", 10.01),
    ("pose", None),
    ("assigned", None),
    ("calibrated", False),
    ("decision.is_stop", True),
])
def test_invalid_tracking_frame_zeros_both_velocities(field, value):
    result = verified_frame()
    owner, _, attribute = field.rpartition(".")
    setattr(getattr(result, owner) if owner else result, attribute, value)
    event = tracking_event(result, received_at=10.0, max_pose_age_s=0.5)
    assert not event.valid
    assert (event.forward_mps, event.turn_rps) == (0.0, 0.0)
    assert event.reason


def test_identity_conflict_zeroes_armed_arbiter_until_tracking_is_verified():
    arbiter = ready_arbiter()
    arbiter.intent(Intent.FOLLOW)
    assert arbiter.decision(10.0).forward_mps == 0.2

    result = verified_frame()
    result.target.identity_conflict = True
    result.target.conflict_progress = (2, 5)
    event = tracking_event(result, received_at=10.1, max_pose_age_s=0.5)
    assert result.nav_input.target_verified
    assert not event.valid and (event.forward_mps, event.turn_rps) == (0.0, 0.0)
    assert event.reason == "identity conflict 2/5"
    arbiter.update_tracking(event)
    decision = arbiter.decision(10.1)
    assert (decision.forward_mps, decision.turn_rps, decision.reason) == (0.0, 0.0, event.reason)

    recovered = tracking_event(verified_frame(), received_at=10.2, max_pose_age_s=0.5)
    assert recovered == Tracking(10.2, 0.2, 0.1, True, "FOLLOW")
    arbiter.update_tracking(recovered)
    assert arbiter.decision(10.2).forward_mps == 0.2

    arbiter.worker_restarted()
    arbiter.worker_health(True)
    arbiter.update_tracking(recovered)
    assert arbiter.decision(10.2).forward_mps == 0.0
