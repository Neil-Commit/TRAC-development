from dataclasses import replace
from math import radians, remainder, pi

import pytest

from trac_phase3.arbiter import DecisionEngine
from trac_phase3.contracts import Intent, State
from trac_phase3.registry import load_config
from trac_phase3.tag_recovery import project_lop
from trac_phase3.wire import FRAME, pack_frame, pack_telemetry, unpack_capture_pose, unpack_telemetry
from test_supervisor import health, say, track, workshop


def step(engine, now, *, yaw=0., intent=None, connected=True, drop=False, **observation):
    fields = {"frame_seq": 1, "stable_tag_pose": True, "capture_pose": (0., 0., yaw or 0.),
              "bridge_session": 5, **observation}
    events = [] if drop else [
        replace(track(now), payload=replace(track(now).payload, **fields))
    ]
    if intent:
        events.append(say(intent, now - .001))
    workers = health(now)
    workers["actuator"] = replace(workers["voice"], state=State.HEALTHY if connected else State.STALE)
    feedback = replace(workshop(now), yaw_rad=yaw, position_xy=(0., 0.), bridge_session=5)
    return engine.decide(events, workers, {}, connected, now, feedback)


def armed(offset=0., yaw=0.):
    cfg = load_config(profile="webots")
    engine = DecisionEngine(cfg, {"tracking": .6, "voice": 1.5})
    step(engine, 10., center_error=offset, angle_deg=40. * offset, yaw=yaw)
    assert step(engine, 10.1, intent=Intent.FOLLOW, center_error=offset,
                angle_deg=40. * offset, yaw=yaw).motion_authorized
    return engine


def lost(engine, now, **kwargs):
    return step(engine, now, tag_visible=False, tag_id=None, person_verified=False, valid=False, **kwargs)


def begin_scan(engine, yaw=0.):
    for index in range(12):
        d = lost(engine, 10.2 + .25 * index, yaw=yaw)
        assert d.recovery == "search_wait" and not d.motion_authorized
    return lost(engine, 13.2, yaw=yaw)


@pytest.mark.parametrize("offset, direction", [(-.7, 1), (.7, -1), (.02, 0)])
def test_only_rotation_when_visible_pose_uncertain(offset, direction):
    engine = armed()
    d = step(engine, 10.2, person_verified=False, valid=False, distance_m=.7, center_error=offset)
    assert d.recovery == "centering" and d.forward_mps == 0
    assert d.turn_rps == pytest.approx(direction * .22)
    d = step(engine, 10.3, person_verified=False, valid=False, distance_m=.4, center_error=offset)
    assert not d.motion_authorized


@pytest.mark.parametrize("direction", [-1, 1])
def test_measured_sweep_checks_both_sides_and_restores_wrapped_heading(direction):
    base = direction * radians(175)
    engine = armed(-direction * .4, base)
    assert begin_scan(engine, base).turn_rps * direction > 0
    path = [(20, "search", 1), (40, "search", -1), (0, "search", -1),
            (-40, "search_return", 1), (-20, "search_return", 1), (0, "search_hold", 0)]
    for index, (angle, mode, turn_sign) in enumerate(path, 1):
        d = lost(engine, 13.2 + index * 2.5,
                 yaw=remainder(base + direction * radians(angle), 2 * pi))
        assert d.forward_mps == 0
        assert d.recovery == mode
        assert (d.turn_rps > 0) - (d.turn_rps < 0) == turn_sign * direction
    assert "Returned to scan start" in d.reason
    d = step(engine, 30., center_error=.5, person_verified=False, valid=False)
    assert d.recovery == "search_hold" and not d.motion_authorized
    d = step(engine, 30.05, center_error=.5, stable_tag_pose=False)
    assert d.recovery == "search_hold" and not d.motion_authorized
    assert step(engine, 30.1, center_error=0.).forward_mps > 0


@pytest.mark.parametrize("interruption", ["stop", "emergency", "disconnected", "stale", "crowd"])
def test_search_cancels_on_stop_or_invalid_inputs(interruption):
    engine = armed(.4)
    assert begin_scan(engine).turn_rps < 0
    if interruption == "emergency":
        engine.state.emergency = True
    d = lost(engine, 13.7, intent=Intent.STOP if interruption == "stop" else None,
             connected=interruption != "disconnected", drop=interruption == "stale",
             num_people=2 if interruption == "crowd" else 0)
    assert not d.motion_authorized
    assert not lost(engine, 13.8).motion_authorized
    if interruption in ("stale", "crowd", "disconnected"):
        d = step(engine, 13.9, center_error=.5, person_verified=False, valid=False)
        assert d.recovery == "search_hold" and not d.motion_authorized


@pytest.mark.parametrize("leg", ["initial", "opposite", "return"])
def test_tag_returns_in_each_search_leg(leg):
    engine = armed(.45)
    assert begin_scan(engine).turn_rps < 0
    if leg != "initial":
        d = lost(engine, 15.5, yaw=radians(-40))
        assert d.turn_rps > 0
    if leg == "return":
        assert lost(engine, 21., yaw=radians(40)).recovery == "search_return"
    d = step(engine, 21.1, center_error=-.35, person_verified=False, valid=False)
    assert d.recovery == "centering" and d.turn_rps > 0 and d.forward_mps == 0
    assert step(engine, 21.2, center_error=0.).forward_mps > 0


def test_stop_cancels_return_before_reaching_start():
    engine = armed(.45)
    assert begin_scan(engine).turn_rps < 0
    assert lost(engine, 16.7, yaw=radians(-40)).turn_rps > 0
    assert lost(engine, 23.7, yaw=radians(40)).recovery == "search_return"
    d = lost(engine, 23.8, yaw=radians(39), intent=Intent.STOP)
    assert not d.motion_authorized and d.last_observed_position is None
    assert not lost(engine, 24., yaw=radians(39)).motion_authorized


def test_missing_heading_and_wall_timeout_stop_search():
    engine = armed()
    assert not lost(engine, 10.2, yaw=None).motion_authorized
    assert not lost(engine, 13.3).motion_authorized
    engine = armed()
    assert begin_scan(engine).motion_authorized
    d = lost(engine, 35.3)
    assert not d.motion_authorized and d.recovery == "search_hold"


def test_yaw_telemetry_supports_both_controller_versions():
    for yaw in (None, -pi, pi):
        feedback = replace(workshop(10.), yaw_rad=yaw)
        assert unpack_telemetry(pack_telemetry(7, feedback)) == (7, feedback)
    with pytest.raises(ValueError):
        unpack_telemetry(pack_telemetry(7, replace(workshop(10.), yaw_rad=float("nan"))))


def test_capture_pose_projects_right_bearing_using_the_capture_heading():
    obs = replace(track(10.).payload, capture_pose=(3., -2., pi / 2), angle_deg=30., distance_m=2.)
    lop = project_lop(obs, 10., .28)
    assert (lop.x_m, lop.y_m) == pytest.approx((4., -2. + .28 + 3**.5))
    assert lop.captured == 10.
    feedback = replace(workshop(10.), position_xy=(3., -2.), yaw_rad=pi / 2)
    assert unpack_telemetry(pack_telemetry(7, feedback)) == (7, feedback)
    assert unpack_capture_pose(pack_frame(1, 10., 640, 360, 1.4, 1, feedback, b"CAM4")[FRAME.size:]) == obs.capture_pose


def test_wait_freezes_lop_through_a_tag_glimpse_and_uses_current_heading():
    engine = armed(.45)
    initial = lost(engine, 10.2)
    assert initial.recovery == "search_wait" and initial.scan_not_before == 13.2
    glimpse = step(engine, 11., center_error=-.5, angle_deg=-50., person_verified=False, valid=False)
    assert glimpse.recovery == "search_wait" and glimpse.forward_mps == glimpse.turn_rps == 0
    assert glimpse.last_observed_position == initial.last_observed_position
    assert lost(engine, 13.19).recovery == "search_wait"
    d = lost(engine, 13.2, yaw=-.7)
    assert d.recovery == "search" and d.turn_rps > 0 and d.forward_mps == 0


def test_ambiguity_before_loss_holds_without_replacing_the_saved_point():
    engine = armed()
    lop = engine.tag_recovery.last_observed_position
    d = step(engine, 10.2, person_verified=False, valid=False, ambiguous=True, num_people=2)
    assert not d.motion_authorized and d.last_observed_position == lop
    d = lost(engine, 10.3, num_people=2)
    assert d.recovery == "" and not d.motion_authorized
    d = lost(engine, 10.4)
    assert d.recovery == "search_wait" and d.last_observed_position == lop


@pytest.mark.parametrize("outcome", ["verified", "stop", "stale", "old_session"])
def test_wait_ends_without_search_on_verification_or_interruption(outcome):
    engine = armed()
    assert lost(engine, 10.2).recovery == "search_wait"
    if outcome == "verified":
        d = step(engine, 10.4, center_error=0.)
        assert d.motion_authorized and d.scan_not_before is None
        assert lost(engine, 10.5).scan_not_before == 13.5
    else:
        d = lost(engine, 10.7, drop=outcome == "stale", bridge_session=4 if outcome == "old_session" else 5,
                 intent=Intent.STOP if outcome == "stop" else None)
        assert not d.motion_authorized and d.last_observed_position is None
        assert not lost(engine, 13.3).motion_authorized


def sample(engine, now, seq, *, age=0., feedback_age=0., yaw=0., x=0., session=5,
           restart=0, fault=False, intent=None, **values):
    event = track(now - age, seq)
    fields = dict(tag_id=None, tag_visible=False, person_verified=False, valid=False, frame_seq=seq,
                  bridge_session=session, tracking_state="TARGET_LOST_OR_AMBIGUOUS")
    fields.update(values)
    events = [replace(event, payload=replace(event.payload, **fields))]
    if intent:
        events.append(say(intent, now - .001))
    fb = replace(workshop(now - feedback_age), position_xy=(x, 0.), yaw_rad=yaw, bridge_session=session)
    workers = health(now, restart)
    workers["actuator"] = workers["voice"]
    return engine.decide(events, workers, {"tracking": "fault"} if fault else {}, True, now, fb)


@pytest.mark.parametrize("leg", ["wait", "first", "opposite", "return"])
@pytest.mark.parametrize("delay", [{"age": .36}, {"feedback_age": .26}])
def test_pause_requires_independent_captures_without_resetting_leg_or_deadline(leg, delay):
    engine = armed()
    yaw = 0.
    if leg == "wait":
        lost(engine, 10.2)
        now = 13.15
    else:
        begin_scan(engine)
        now = 13.6
        if leg in ("opposite", "return"):
            yaw = radians(-40.)
            lost(engine, 17., yaw=yaw)
            now = 17.5
        if leg == "return":
            yaw = radians(40.)
            lost(engine, 24., yaw=yaw)
            now = 24.5
    r = engine.tag_recovery
    initial = r.last_observed_position, r.scan_not_before, r.scan_leg, r.started, r.start_heading, r.travel
    for t, seq, kwargs in [(0., 5, delay), (.05, 6, {}), (.08, 6, {}), (.15, 7, {})]:
        d = sample(engine, now+t, seq, yaw=yaw, **kwargs)
        assert d.recovery == "search_paused" and not d.motion_authorized
        assert d.forward_mps == d.turn_rps == 0.
        assert (r.last_observed_position, r.scan_not_before, r.scan_leg, r.started, r.start_heading, r.travel) == initial
    d = sample(engine, now+.22, 8, yaw=yaw)
    assert d.recovery == ("search_return" if leg == "return" else "search")
    assert d.forward_mps == 0 and d.turn_rps != 0
    assert r.scan_leg == initial[2] and r.pauses == 1
    if leg != "wait":
        assert r.started == initial[3] and r.start_heading == initial[4]


@pytest.mark.parametrize("bad", [
    {"num_people": 2}, {"ambiguous": True}, {"identity_conflict": True}, {"person_changed": True},
    {"tag_id": 9, "tag_visible": True}, {"frame_seq": 0}, {"session": 8}, {"yaw": None},
    {"x": .031}, {"yaw": radians(3.1)}, {"age": .51}, {"feedback_age": .52},
    {"intent": Intent.STOP}, {"intent": Intent.OPEN_ENGINE}, {"fault": True}, {"restart": 1}
])
def test_pause_never_overrides_hard_cancellation(bad):
    engine = armed()
    begin_scan(engine)
    assert sample(engine, 13.6, 4, age=.36).recovery == "search_paused"
    assert not sample(engine, 13.7, 5, **bad).motion_authorized
    for i in range(6):
        assert not sample(engine, 13.8+i*.05, 6+i).motion_authorized
    assert engine.tag_recovery.last_observed_position is None


@pytest.mark.parametrize("mode", ["single", "cumulative", "count", "deadline", "rotation", "reverse"])
def test_pause_budgets_are_bounded(mode):
    engine = armed()
    begin_scan(engine)
    r = engine.tag_recovery
    if mode == "deadline":
        sample(engine, 35.1, 5, age=.36)
        d = sample(engine, 35.21, 6)
    elif mode == "reverse":
        d = sample(engine, 13.6, 5, yaw=radians(4))
    elif mode == "rotation":
        r.travel = radians(175.)
        d = sample(engine, 13.6, 5, age=.36, yaw=radians(-1.5))
    else:
        t = 13.6
        for index in range(3):
            seq = 10*index+5
            d = sample(engine, t, seq, feedback_age=.26)
            if mode == "single":
                d = sample(engine, t+.50, seq+1)
                break
            if r.exhausted:
                break
            for i in (1, 2, 3):
                d = sample(engine, t+i*(.14 if mode == "cumulative" else .05), seq+i)
            if r.exhausted:
                break
            t += .45
    assert not d.motion_authorized and r.exhausted
    assert r.cause == dict(single="PAUSE_TIMEOUT", cumulative="PAUSE_TIMEOUT", count="PAUSE_LIMIT",
                           deadline="SEARCH_TIMEOUT", rotation="ROTATION_LIMIT", reverse="UNEXPECTED_ROTATION")[mode]


@pytest.mark.parametrize("name,value", [
    ("pause_s", .6), ("pause_total_s", .30), ("pause_limit", 3), ("pause_limit", True),
    ("resume_frames", 2), ("resume_frames", 3.5), ("pause_yaw_deg", 4), ("pause_drift_m", 0.)
])
def test_pause_limits_are_validated(name, value):
    from trac_phase3.registry import validate_profile
    cfg = load_config(profile="webots")
    cfg["tag_recovery"][name] = value
    with pytest.raises(ValueError):
        validate_profile(cfg)


@pytest.mark.parametrize("stop", ["emergency", "disconnect", "cancel"])
def test_operator_or_bridge_stop_during_pause_disarms_or_holds(stop):
    engine = armed()
    begin_scan(engine)
    assert sample(engine, 13.6, 4, age=.36).recovery == "search_paused"
    engine.state.emergency = stop == "emergency"
    d = lost(engine, 13.7, connected=stop != "disconnect", intent=Intent.CANCEL if stop == "cancel" else None)
    assert not d.motion_authorized and d.last_observed_position is None
    assert d.recovery_progress.cause == dict(emergency="EMERGENCY_STOP", disconnect="BRIDGE_DISCONNECTED",
                                             cancel="VOICE_STOP")[stop]
    engine.state.emergency = False
    for i in range(5):
        assert not sample(engine, 13.8 + i * .05, 6 + i).motion_authorized


def test_pause_telemetry_reports_zero_and_original_progress():
    import json
    from types import SimpleNamespace
    from trac_phase3.telemetry import status
    engine = armed()
    begin_scan(engine)
    d = sample(engine, 13.6, 4, age=.36, yaw=radians(-3.))
    runtime = SimpleNamespace(cfg=engine.cfg, feedback=workshop(13.6), max_gap=0.)
    message = json.loads(status(runtime, (d, health(13.6), engine.samples, 0)))
    assert message["velocity"] == [0., 0.] and message["recovery"] == "search_paused"
    progress = message["progress"]
    assert progress["cause"] == "TRACKING_DELAY" and progress["leg"] == 0
    assert progress["travel_deg"] == pytest.approx(3.) and progress["start_deg"] == 0.


def test_slow_full_retry_only_defers_extra_decode(monkeypatch):
    import numpy as np
    from trac_phase3.workers import tracking_adapter
    cfg = load_config(profile="webots")
    monkeypatch.syspath_prepend(str(cfg["phase0_root"] / "src"))
    from trac.detector import AprilTagDetector, TagConfig, TagDetection

    detector = tracking_adapter.webots_detector(AprilTagDetector, TagConfig(fallback_enabled=True), 15)
    image = np.zeros((360, 640), dtype=np.uint8)
    calls, clock = [], [10.]
    monkeypatch.setattr(tracking_adapter, "monotonic", lambda: clock[0])

    def decode(target, gray):
        calls.append("primary" if target is detector._detector else "retry")
        if calls[-1] == "retry":
            clock[0] += .11
        if visible and calls[-1] == "primary":
            return [TagDetection(0, np.array([[90,90], [110,90], [110,110], [90,110]]))]
        return []

    monkeypatch.setattr(detector, "_decode", decode)
    visible = False
    detector.detect(image, clock[0])
    assert calls == ["primary", "retry"]
    clock[0] += .03
    detector.detect(image, clock[0])
    assert calls[2:] == ["primary"]
    clock[0] += .13
    detector.detect(image, clock[0])
    assert calls[3:] == ["primary", "retry"]
    visible = True
    assert detector.detect(image, clock[0])[0].tag_id == 0
    visible = False
    clock[0] += .05
    detector.detect(image, clock[0])
    assert calls[-2:] == ["primary", "retry"] and detector.retry_box is not None
    detector.reset()
    detector.detect(image, clock[0])
    assert calls[-2:] == ["primary", "retry"] and detector.retry_box is None
