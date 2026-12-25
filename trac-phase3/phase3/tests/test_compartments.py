from dataclasses import replace

import pytest

from trac_phase3.contracts import (COMPARTMENTS, HOLD, OPEN_REQUESTS, ActuatorCommand,
                                   DrawerAction, DrawerFeedback, Intent, VoiceIntent)
from trac_phase3.event_bus import valid_payload
from trac_phase3.compartment_controller import validate_config
from trac_phase3.registry import load_config
from test_supervisor import armed, health, say, stopped, track


def tick(engine, t, *commands, positions=(0., 0., 0.), still=True, applied=0, conflict=False,
         missing=False, stamp=None, faults=None, restart=0, visible=True, fault=False):
    h = health(t, restart)
    event = track(t)
    event = replace(event, payload=replace(event.payload, identity_conflict=conflict,
                    tag_visible=visible, person_verified=visible))
    events = [event] + [say(command, t - .001) for command in commands]
    feedback = None if missing else DrawerFeedback(t if stamp is None else stamp, positions, still, applied, fault)
    return engine.decide(events, h, faults or {}, True, t, feedback)


def opening():
    e = armed()
    d = tick(e, 10.2, Intent.OPEN_ENGINE)
    stopped(d)
    assert d.drawer == HOLD
    d = tick(e, 10.3)
    assert d.drawer.action == DrawerAction.OPEN
    return e, d.drawer.action_id


@pytest.mark.parametrize("intent,name", OPEN_REQUESTS.items())
def test_stop_confirm_open_close_and_rearm(intent, name):
    e = armed()
    d = tick(e, 10.2, intent, still=False)
    stopped(d)
    assert d.drawer == HOLD and d.compartment == name
    assert tick(e, 10.3, still=False).drawer == HOLD
    d = tick(e, 10.4)
    assert d.drawer.action == DrawerAction.OPEN
    assert ActuatorCommand.from_decision(d).drawer == d.drawer
    assert tick(e, 10.5, intent).drawer == d.drawer
    i = COMPARTMENTS.index(name)
    xs = tuple(.27 if j == i else 0. for j in range(3))
    assert tick(e, 10.6, positions=xs).drawers[i].state == "OPENING"
    opened = tick(e, 10.7, positions=xs, applied=d.drawer.action_id)
    assert opened.drawers[i].state == "OPEN" and opened.drawer == HOLD
    stopped(tick(e, 10.8, Intent.FOLLOW, positions=xs))
    assert tick(e, 10.9, intent, positions=xs).drawer == HOLD
    other = next(c for c in OPEN_REQUESTS if c != intent)
    assert tick(e, 11., other, positions=xs).compartment == name
    assert tick(e, 11.1, Intent.CLOSE, positions=xs).drawer == HOLD
    closing = tick(e, 11.2, positions=xs)
    assert closing.drawer.action == DrawerAction.CLOSE
    stopped(tick(e, 11.3, applied=closing.drawer.action_id))
    assert tick(e, 11.4, Intent.FOLLOW).motion_authorized


@pytest.mark.parametrize("stop", [Intent.STOP, Intent.CANCEL])
def test_interruption_is_hold_and_never_implies_close(stop):
    e, aid = opening()
    xs = (.12, 0., 0.)
    d = tick(e, 10.4, Intent.OPEN_ENGINE, stop, Intent.CLOSE, positions=xs, applied=aid)
    assert d.drawer == HOLD and d.drawers[0].state == "HALTED"
    stopped(tick(e, 10.5, Intent.FOLLOW, positions=xs))
    assert tick(e, 10.6, positions=xs).drawer == HOLD
    tick(e, 10.7, Intent.CLOSE, positions=xs)
    assert tick(e, 10.8, positions=xs).drawer.action == DrawerAction.CLOSE


@pytest.mark.parametrize("problem", [
    {"faults": {"voice": "microphone"}}, {"faults": {"tracking": "camera"}},
    {"missing": True}, {"stamp": 9.9}, {"restart": 1}, {"fault": True}, {"still": False},
    {"positions": (.1, .2, 0.)}, {"positions": (float("nan"), 0., 0.)},
    {"positions": (.28, 0., 0.)}, {"positions": (0., 0., .1)}, {"conflict": True},
])
def test_interruption_never_replays_pending_action(problem):
    e, _ = opening()
    d = tick(e, 10.4, **problem)
    stopped(d)
    assert d.drawer == HOLD
    d = tick(e, 10.5, positions=(.1, 0., 0.))
    stopped(d)
    assert d.drawer == HOLD


def test_emergency_and_timeout():
    e, _ = opening()
    e.state.emergency = True
    assert tick(e, 10.4).drawer == HOLD
    e.state.emergency = False
    assert tick(e, 10.5).drawer == HOLD
    e, _ = opening()
    d = tick(e, 14.3)
    assert d.drawer == HOLD and "drawers" in d.blocking_sources
    assert d.drawers[0].state == "FAULT"
    stopped(tick(e, 14.4, Intent.FOLLOW))
    e.drawers.reset()
    stopped(tick(e, 14.5))


def test_close_range_and_identity_conflict():
    e = armed()
    tick(e, 10.2, Intent.OPEN_ENGINE, conflict=True)
    assert tick(e, 10.3).drawer == HOLD
    tick(e, 10.4, Intent.OPEN_ENGINE, visible=False)
    d = tick(e, 10.5, visible=False)
    assert d.drawer.action == DrawerAction.OPEN
    stopped(d)


def test_stale_tracking_cancels_drawer():
    e, _ = opening()
    d = e.decide([], health(11.), {}, True, 11., DrawerFeedback(11., stationary=True))
    assert d.drawer == HOLD and "tracking" in d.blocking_sources


def test_mismatched_compartment_is_rejected():
    assert not valid_payload(VoiceIntent(Intent.OPEN_ENGINE, "CHASSIS"))
    assert not valid_payload(VoiceIntent(Intent.CLOSE, "ENGINE"))
    assert valid_payload(VoiceIntent(Intent.OPEN_ENGINE, "ENGINE"))


@pytest.mark.parametrize("key,value", [("travel_m", .3), ("speed_mps", 0), ("timeout_s", 1.),
                                        ("mapping", {}), ("feedback_ttl_s", float("nan"))])
def test_invalid_configuration(key, value):
    with pytest.raises(ValueError):
        validate_config(dict(load_config()["compartments"], **{key: value}))


def test_missing_feedback_is_never_a_legacy_world():
    e = armed()
    d = e.decide([track(10.2)], health(10.2), {}, True, 10.2, None)
    stopped(d)
    assert "drawers" in d.blocking_sources


def test_follow_captured_before_closure_is_not_a_fresh_request():
    e, aid = opening()
    tick(e, 10.4, Intent.CLOSE, positions=(.27, 0., 0.), applied=aid)
    closing = tick(e, 10.5, positions=(.27, 0., 0.))
    stopped(tick(e, 10.6, Intent.FOLLOW, applied=closing.drawer.action_id))
    assert tick(e, 10.7, Intent.FOLLOW).motion_authorized
