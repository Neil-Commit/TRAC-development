from dataclasses import replace
import pytest
from trac_phase3.arbiter import DecisionEngine
from trac_phase3.contracts import Intent, State
from trac_phase3.registry import load_config
from test_supervisor import health, say, track, workshop
from test_tracking_search import sample


def waiting():
    e = DecisionEngine(load_config(profile="webots"), {"tracking": .6, "voice": 1.5})
    h = health()
    h["tracking"] = replace(h["tracking"], state=State.STARTING)
    d = e.decide([say(Intent.FOLLOW, 9.99)], h, {}, True, 10., workshop(10.))
    assert not d.motion_authorized and not e.state.follow and e.state.follow_pending_until == 13.
    return e


def test_early_follow_waits_for_verified_pose():
    e = waiting()
    uncertain = replace(track(10.5), payload=replace(track(10.5).payload, person_verified=False))
    assert not e.decide([uncertain], health(10.5), {}, True, 10.5, workshop(10.5)).motion_authorized
    assert e.decide([track(10.6)], health(10.6), {}, True, 10.6, workshop(10.6)).motion_authorized


@pytest.mark.parametrize("cause", ["expired", "stop", "emergency", "actuator_disconnect", "worker_fault", "event_fault", "restart"])
def test_early_follow_does_not_replay_after_cancel_or_timeout(cause):
    e = waiting()
    t = 13.1 if cause == "expired" else 10.5
    h = health(t, restart=int(cause == "restart"))
    h["tracking"] = replace(h["tracking"], state=State.FAULT if cause == "worker_fault" else State.STARTING)
    events = [say(Intent.STOP, t)] if cause == "stop" else []
    e.state.emergency = cause == "emergency"
    faults = {"tracking": "invalid tracking event"} if cause == "event_fault" else {}
    assert not e.decide(events, h, faults, cause != "actuator_disconnect", t, workshop(t)).motion_authorized
    e.state.emergency = False
    assert not e.decide([track(t+.1)], health(t+.1, restart=int(cause == "restart")), {},
                        True, t+.1, workshop(t+.1)).motion_authorized


def test_webots_tag_loss_denies_even_valid_pose_only_turn():
    e = waiting()
    assert e.decide([track(10.1)], health(10.1), {}, True, 10.1, workshop(10.1)).motion_authorized
    missing = replace(track(10.2), payload=sample())
    d = e.decide([missing], health(10.2), {}, True, 10.2, workshop(10.2))
    assert "tag" in d.blocking_sources and (d.forward_mps, d.turn_rps) == (0., 0.)
