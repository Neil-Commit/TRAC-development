from queue import Queue
from dataclasses import replace
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
import socket
import pytest

from src import audio_input, recognizer
from src.config_loader import load_all
from src.command_processor import CommandProcessor
from fakes import FakeSD, FakeWake, FakeCommand, wake_chunk, say_chunk
from trac_bridge import Link
from trac_phase3.contracts import ActuatorCommand, Intent, State, WorkerHealth, WorkerEvent
from trac_phase3.registry import load_config
from trac_phase3.workers.voice_adapter import VoiceAdapter, translate
from trac_phase3.actuators.webots import Webots
from trac_phase3.wire import REPLY, ZERO, decode_reply
from trac_phase3.event_bus import EventBus
from trac_phase3.contracts import VoiceIntent
from test_supervisor import armed, health


def wait_for(check):
    deadline = monotonic() + 3
    while monotonic() < deadline:
        if check():
            return
        sleep(.01)
    raise AssertionError("Timed out waiting for integration event")


@pytest.mark.parametrize("intent", list(Intent))
def test_real_phase1_mapping(intent):
    cfg = load_all()
    processor = CommandProcessor(cfg.commands, cfg.tool_status)
    spec = next(s for s in cfg.commands.commands if s.intent.value == intent.value)
    result = processor.process_text("track " + spec.command_phrase, cfg.settings.wake.phrases)
    translated = translate(result, cfg)
    assert translated.intent == intent and translated.compartment == spec.compartment
    assert translate(processor.process_text("track nonsense words", cfg.settings.wake.phrases), cfg) is None


def test_voice_worker_and_mic_overflow(monkeypatch):
    sd = FakeSD()
    monkeypatch.setattr(audio_input, "_load_sounddevice", lambda: sd)
    monkeypatch.setattr(recognizer, "VoskBackend", lambda path, settings, commands:
                        SimpleNamespace(wake=FakeWake(), command=FakeCommand()))
    worker = VoiceAdapter(load_config(), None)
    worker.start()
    try:
        wait_for(lambda: sd.streams)
        sd.last_stream.push(wake_chunk("track"))
        sd.last_stream.push(say_chunk("stop"))
        wait_for(lambda: worker.health().sequence >= 3)
        events = worker.poll_events()
        assert len(events) == 1 and events[0].payload.intent == Intent.STOP
        sd.last_stream.callback.__self__.dropped_chunks += 1
        wait_for(lambda: worker.health().state == State.FAULT)
    finally:
        worker.stop()
    assert sd.last_stream.closed


def test_recognizer_failure(monkeypatch):
    def fail(*args):
        raise RuntimeError("no model")
    monkeypatch.setattr(recognizer, "VoskBackend", fail)
    worker = VoiceAdapter(load_config(), None)
    worker.start()
    wait_for(lambda: worker.health().state == State.FAULT)
    worker.stop()
    assert worker.health().error == "no model"


@pytest.mark.parametrize("changes", [
    {"v": -1.}, {"v": float("nan")}, {"w": 1.1}, {"expiry": float("inf")},
    {"expiry": 9.}, {"expiry": 11.}, {"seq": 1}, {"magic": b"FAKE"}, {"decision": 0}])
def test_invalid_wire_commands(changes):
    fields = dict(magic=b"CMD2", seq=2, decision=1, expiry=10.2, v=.5, w=0.,
                  aid=0, action=0, index=0, target=0.)
    fields.update(changes)
    with pytest.raises(ValueError):
        decode_reply(REPLY.pack(*fields.values()), 2, 10.)


def test_loopback_watchdog_stop_and_disconnect():
    cfg = dict(load_config(), port=0, camera_width=2, camera_height=2)
    frames = Queue(1)
    server = Webots(cfg, frames)
    server.connect()
    link = Link(server.server.getsockname())
    thread = Thread(target=link.run, daemon=True)
    thread.start()
    def send(n):
        link.send((n, monotonic(), 2, 2, 1.4, bytes([n])*16))
    try:
        assert link.speeds(monotonic()) == ZERO
        send(1)
        wait_for(lambda: server.health().state == State.HEALTHY)
        assert link.speeds(monotonic()) == ZERO
        server.apply(ActuatorCommand(1, .2, 0., monotonic()+.25))
        send(2)
        wait_for(lambda: link.speeds(monotonic()) == (2., 2.))
        assert frames.get_nowait()[-1] == bytes([2])*16
        assert link.speeds(monotonic()+.31) == ZERO
        server.stop()
        send(3)
        wait_for(lambda: link.speeds(monotonic()) == ZERO)
        server.apply(ActuatorCommand(2, .2, 0., monotonic()+.25))
        send(4)
        wait_for(lambda: link.speeds(monotonic()) != ZERO)
        server.close()
        send(5)
        wait_for(lambda: link.speeds(monotonic()) == ZERO)
    finally:
        link.done.set()
        thread.join(2)
        server.close()


def test_health_overflow_and_stop_latch():
    bus = EventBus({"voice": VoiceIntent}, capacity=1)
    bus.publish(WorkerEvent("voice", 1, 10.1, WorkerHealth(State.HEALTHY, 10.1)), 10.2)
    assert not bus.publish(WorkerEvent("voice", 2, 10.2, VoiceIntent(Intent.STOP)), 10.2)
    engine = armed()
    items, faults = bus.drain()
    d = engine.decide(items, health(), faults, True, 10.2)
    assert not d.motion_authorized and "voice" in d.blocking_sources and not engine.state.follow
