from queue import Queue
from itertools import count
import sys
from dataclasses import replace
import pytest
from trac_phase3.registry import load_config, build
from trac_phase3.runtime import SupervisorRuntime
from trac_phase3.contracts import State, Intent, VoiceIntent, WorkerHealth, WorkerEvent, TrackingObservation
from trac_phase3.actuators.simulated import Simulated
from test_supervisor import track


@pytest.fixture(autouse=True)
def advance_clock(monkeypatch):
    ticks = count(10000)
    def clock():
        return next(ticks) / 1000
    monkeypatch.setattr(sys.modules[__name__], "monotonic", clock, raising=False)
    monkeypatch.setattr("trac_phase3.runtime.monotonic", clock)
    monkeypatch.setattr("trac_phase3.actuators.simulated.monotonic", clock)


class Stub:
    def __init__(self, name):
        self.name, self.ttl, self.seq, self.restart = name, 1., 0, 0
        self.pending = []
        self.state = State.HEALTHY

    def start(self):
        self.state = State.HEALTHY
        self.restart += 1
        self.seq = 0

    def stop(self):
        self.state = State.STOPPED
        self.pending.clear()

    def health(self):
        return WorkerHealth(self.state, monotonic(), restarts=self.restart)

    def send(self, payload):
        self.seq += 1
        self.pending.append(WorkerEvent(self.name, self.seq, monotonic(), payload))

    def poll_events(self):
        items, self.pending = self.pending, []
        return items


def factory(cfg, frames):
    types = {"tracking": TrackingObservation, "voice": VoiceIntent}
    return {name: Stub(name) for name in types}, types, Simulated(cfg, frames)


def test_runtime_restart_emergency_and_recovery():
    runtime = SupervisorRuntime(load_config(), factory)
    runtime.output.connect()
    v, t = runtime.workers["voice"], runtime.workers["tracking"]
    def observe():
        t.send(track(monotonic()).payload)
        return runtime.tick()
    assert not observe().motion_authorized
    v.send(VoiceIntent(Intent.FOLLOW))
    assert observe().motion_authorized
    runtime.request("voice")
    assert not observe().motion_authorized
    assert not observe().motion_authorized
    v.send(VoiceIntent(Intent.FOLLOW))
    assert observe().motion_authorized
    runtime.request("reset")
    runtime.request("emergency")
    assert observe().reason == "emergency stop"
    runtime.request("reset")
    assert not observe().motion_authorized
    v.send(VoiceIntent(Intent.FOLLOW))
    assert observe().motion_authorized
    t.state = State.FAULT
    assert not runtime.tick().motion_authorized
    assert runtime.output.command.forward_mps == runtime.output.command.turn_rps == 0
    t.state = State.HEALTHY
    assert not observe().motion_authorized


def test_lidar_extension():
    cfg = load_config()
    assert "lidar" not in build(cfg, Queue(1))[0]
    cfg["workers"]["lidar"]["enabled"] = True
    worker = build(cfg, Queue(1))[0]["lidar"]
    worker.start()
    try:
        assert worker.health().state == State.STARTING
        worker.submit(.2)
        assert worker.wake.wait(1)
        assert worker.poll_events()[0].payload.closest_distance_m == .2
    finally:
        worker.stop()


def test_legacy_unverified_flag_cannot_grant_motion():
    r = SupervisorRuntime(load_config(), factory)
    r.output.connect()
    t = r.workers["tracking"]
    sample = track(monotonic()).payload
    t.send(sample)
    r.tick()
    r.workers["voice"].send(VoiceIntent(Intent.FOLLOW))
    t.send(replace(sample, status="PERSON_PREDICTED", person_verified=False))
    assert not r.tick().motion_authorized
    t.send(replace(sample, tag_id=9))
    assert "tag" in r.tick().blocking_sources
    t.send(replace(sample, tag_visible=False))
    assert not r.tick().motion_authorized
    t.send(sample)
    assert r.tick().motion_authorized


def test_bad_source_and_queue_overflow_hold_zero():
    r = SupervisorRuntime(load_config(), factory)
    r.output.connect()
    v, t = r.workers["voice"], r.workers["tracking"]
    t.send(track(monotonic()).payload)
    r.tick()
    t.pending.append(WorkerEvent("voice", 1, monotonic(), VoiceIntent(Intent.FOLLOW)))
    assert "tracking" in r.tick().blocking_sources
    for _ in range(40):
        v.send(VoiceIntent(Intent.FOLLOW))
    assert "voice" in r.tick().blocking_sources


def test_microphone_change_stops_and_requires_follow():
    runtime = SupervisorRuntime(load_config(), factory)
    runtime.output.connect()
    voice = runtime.workers["voice"]
    voice.cfg = runtime.cfg
    tracking = runtime.workers["tracking"]
    def observe():
        tracking.send(track(monotonic()).payload)
        return runtime.tick()
    observe()
    voice.send(VoiceIntent(Intent.FOLLOW))
    assert observe().motion_authorized
    runtime.request(("microphone", 7))
    assert not observe().motion_authorized
    assert runtime.cfg["microphone"] == 7
    assert voice.restart == 1
    assert not observe().motion_authorized
    voice.send(VoiceIntent(Intent.FOLLOW))
    assert observe().motion_authorized
