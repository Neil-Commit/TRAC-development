from types import SimpleNamespace
from dataclasses import replace
import pytest
from trac_phase3.contracts import (Intent, TrackingObservation, VoiceIntent, ObstacleObservation, DrawerFeedback,
                                   WorkerEvent, State, WorkerHealth, ActuatorCommand)
from trac_phase3.arbiter import DecisionEngine
from trac_phase3.event_bus import EventBus
from trac_phase3.geometry import differential_wheel_speeds, bgra_to_bgr
from trac_phase3.registry import load_config, build
from trac_phase3.workers.tracking_adapter import normalize


def verified_frame():
    return SimpleNamespace(
        frame_time=10.,
        target=SimpleNamespace(status="TAG_VERIFIED", identity_conflict=False, person_changed=False,
                               conflict_progress=None, ambiguous=False, pose_age_s=0.1, reason=""),
        pose_result=SimpleNamespace(frame_time=9.9),
        assigned=SimpleNamespace(tag_id=0), pose=SimpleNamespace(distance_m=1.5, angle_deg=2.), calibrated=True,
        decision=SimpleNamespace(is_stop=False, reason="navigation stop", state=SimpleNamespace(value="FOLLOW"),
                                 command=SimpleNamespace(linear_mps=0.2, angular_rps=0.1)),
        nav_input=SimpleNamespace(target_verified=True))


def track(t=10., seq=1):
    return WorkerEvent("tracking", seq, t, replace(normalize(verified_frame(), 10., .5, 0), pose_expires=t+.5))


def say(intent, t=10.1):
    return WorkerEvent("voice", 1, t, VoiceIntent(intent))


def health(t=10., restart=0):
    return {k: WorkerHealth(State.HEALTHY, t, restarts=restart) for k in ("tracking", "voice")}


def workshop(now):
    return DrawerFeedback(now, supported=False)


def armed():
    engine = DecisionEngine(load_config(), {"tracking": .6, "voice": 1.5})
    assert not engine.decide([track()], health(), {}, True, 10., workshop(10.)).motion_authorized
    d = engine.decide([say(Intent.FOLLOW)], health(), {}, True, 10.1, workshop(10.1))
    assert (d.forward_mps, d.turn_rps) == (.2, .1)
    return engine


def stopped(d):
    assert not d.motion_authorized and (d.forward_mps, d.turn_rps) == (0., 0.)


def test_starts_stopped_and_follow_needs_valid_track():
    engine = DecisionEngine(load_config(), {"tracking": .6, "voice": 1.5})
    stopped(engine.decide([say(Intent.FOLLOW)], health(), {}, True, 10.1, workshop(10.1)))
    stopped(engine.decide([track()], health(), {}, True, 10.2, workshop(10.2)))
    assert engine.decide([say(Intent.FOLLOW, 10.3)], health(), {}, True, 10.3, workshop(10.3)).motion_authorized


@pytest.mark.parametrize("cause", ["stop", "disconnect", "emergency", "stale", "restart", "fault", "voice"])
def test_disarm_and_no_auto_resume(cause):
    engine = armed()
    h = health(restart=int(cause == "restart"))
    if cause == "voice":
        h["voice"] = WorkerHealth(State.FAULT, 10.)
    engine.state.emergency = cause == "emergency"
    events = [say(Intent.STOP), say(Intent.FOLLOW)] if cause == "stop" else []
    stopped(engine.decide(events, h, {"tracking": "failed"} if cause == "fault" else {},
                          cause != "disconnect", 10.7 if cause == "stale" else 10.2, workshop(10.2)))
    engine.state.emergency = False
    stopped(engine.decide([track(11.)], health(11.), {}, True, 11., workshop(11.)))
    assert engine.decide([say(Intent.FOLLOW, 11.1)], health(11.), {}, True, 11.1, workshop(11.1)).motion_authorized


def test_pose_expires_while_tracking_sample_still_fresh():
    stopped(armed().decide([], health(), {}, True, 10.51, workshop(10.51)))


def test_compartment_lock_and_query():
    engine = armed()
    assert engine.decide([say(Intent.QUERY_STATUS)], health(), {}, True, 10.2, workshop(10.2)).motion_authorized
    d = engine.decide([say(Intent.OPEN_ENGINE, 10.21)], health(), {}, True, 10.22, workshop(10.22))
    stopped(d)
    assert d.compartment == "ENGINE"
    stopped(engine.decide([say(Intent.FOLLOW, 10.23)], health(), {}, True, 10.24, workshop(10.24)))
    assert not engine.decide([say(Intent.CANCEL)], health(), {}, True, 10.25, workshop(10.25)).compartment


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
    event = normalize(result, 10., .5, 0)
    assert not event.valid
    assert (event.suggested_forward_mps, event.suggested_turn_rps) == (0.0, 0.0)
    assert event.reason



def test_conflict_with_counted_navigation_frame():
    engine = armed()
    r = verified_frame()
    r.target.identity_conflict = True
    r.target.conflict_progress = (2, 5)
    obs = normalize(r, 10.1, .5, 0)
    assert obs.reason == "identity conflict 2/5" and not obs.valid
    stopped(engine.decide([WorkerEvent("tracking", 2, 10., obs)], health(), {}, True, 10.1, workshop(10.1)))
    assert engine.decide([track(10.2)], health(), {}, True, 10.2, workshop(10.2)).motion_authorized


def test_real_pipeline_conflict_resumes_on_fifth_frame():
    from conflict_scene import replacement_frames
    frames = replacement_frames()
    obs = [normalize(r, r.frame_time, .5, 0) for r in frames]
    assert [o.conflict_progress for o in obs] == [(i, 5) for i in range(1, 5)] + [None]
    assert [o.valid for o in obs] == [False] * 4 + [True]
    assert obs[-1].suggested_forward_mps == 0 and obs[-1].suggested_turn_rps < 0


def test_lidar_clear_block_expire():
    engine = DecisionEngine(load_config(), {"tracking": .6, "voice": 1.5, "lidar": .5})
    h = dict(health(), lidar=WorkerHealth(State.HEALTHY, 10.))
    def scan(d):
        return WorkerEvent("lidar", 1, 10., ObstacleObservation(False, d))
    stopped(engine.decide([track(), scan(1.)], h, {}, True, 10., workshop(10.)))
    assert engine.decide([say(Intent.FOLLOW)], h, {}, True, 10.1, workshop(10.1)).motion_authorized
    stopped(engine.decide([scan(.45)], h, {}, True, 10.2, workshop(10.2)))
    assert engine.decide([scan(.46)], h, {}, True, 10.3, workshop(10.3)).motion_authorized
    stopped(engine.decide([track(10.5)], h, {}, True, 10.51, workshop(10.51)))


def test_latest_fifo_and_overflow_fault():
    bus = EventBus({"tracking": TrackingObservation, "voice": VoiceIntent}, 2)
    for e in (track(), track(10.1, 2), say(Intent.FOLLOW), replace(say(Intent.STOP), sequence=2)):
        assert bus.publish(e, 10.2)
    assert not bus.publish(replace(say(Intent.FOLLOW), sequence=3), 10.2)
    events, faults = bus.drain()
    assert events == [say(Intent.FOLLOW), replace(say(Intent.STOP), sequence=2), track(10.1, 2)]
    assert "voice" in faults and bus.dropped == 1
    assert not bus.publish(track(), 10.3)


@pytest.mark.parametrize("bad", [dict(sequence=0), dict(sequence=True), dict(timestamp_monotonic=float("nan")),
                                  dict(timestamp_monotonic=11.), dict(contract_version=2), dict(payload={}),
                                  dict(payload=replace(track().payload, suggested_turn_rps=float("inf")))])
def test_bad_event_fails_closed(bad):
    bus = EventBus({"tracking": TrackingObservation})
    assert not bus.publish(replace(track(), **bad), 10.)
    assert "tracking" in bus.drain()[1]


def test_required_lidar_cannot_be_disabled():
    cfg = load_config()
    cfg["lidar"]["required"] = True
    with pytest.raises(ValueError):
        build(cfg, None)


@pytest.mark.parametrize("distance", [float("nan"), float("inf"), -1., True, None])
def test_invalid_lidar_requires_restart(distance):
    bus = EventBus({"lidar": ObstacleObservation})
    bad = WorkerEvent("lidar", 1, 10., ObstacleObservation(False, distance))
    good = WorkerEvent("lidar", 2, 10.1, ObstacleObservation(False, 2.))
    assert not bus.publish(bad, 10.)
    assert bus.publish(good, 10.1)
    assert "lidar" in bus.drain()[1]
    bus.reset("lidar")
    assert bus.drain() == ([], {})


def test_lidar_veto_and_stale_recovery():
    engine = DecisionEngine(load_config(), {"tracking": .6, "voice": 1.5, "lidar": .5})
    def cycle(t, *, veto=False, follow=False, send_scan=True):
        h = dict(health(t), lidar=WorkerHealth(State.HEALTHY, t))
        events = [track(t)]
        if follow:
            events.append(say(Intent.FOLLOW, t))
        if send_scan:
            events.append(WorkerEvent("lidar", 1, t, ObstacleObservation(veto, 2.)))
        return engine.decide(events, h, {}, True, t, workshop(t))
    stopped(cycle(10., send_scan=False))
    stopped(cycle(10.1))
    assert cycle(10.2, follow=True).motion_authorized
    stopped(cycle(10.3, veto=True))
    assert cycle(10.4).motion_authorized
    stopped(cycle(10.9, send_scan=False))
    stopped(cycle(11.))
    assert cycle(11.1, follow=True).motion_authorized
