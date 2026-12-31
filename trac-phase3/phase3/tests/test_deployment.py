from dataclasses import replace
from queue import Queue
from time import monotonic, sleep
import subprocess
import sys

import numpy as np
import pytest

from trac_phase3.registry import build, load_config, ROOT
from trac_phase3.contracts import (ActuatorCommand, ActuatorFeedback, CompartmentSensor, Intent,
                                   State, WorkerHealth)
from trac_phase3.arbiter import DecisionEngine
from trac_phase3.process_worker import ProcessWorker
from trac_phase3.worker import Worker
from trac_phase3.cameras.picamera2 import PiCamera, capture_time
from trac_phase3.actuators.uart import UART, request
from trac_phase3.uart_protocol import Packet, HELLO, ACK, STOP, REQUEST, decode
from test_supervisor import track, say, health, stopped
from test_io import wait_for


def test_pi_without_simulator_imports():
    subprocess.run([sys.executable, "-c", """
import sys
sys.path.insert(0,"src")
from queue import Queue
from trac_phase3.registry import load_config, build
for profile in ("pi-sensors", "pi-uart"):
    build(load_config(profile=profile), Queue(1))
assert not any("webots" in key or key in ("controller", "tkinter", "trac_phase3.wire") for key in sys.modules)
"""], cwd=ROOT, check=True)


@pytest.mark.parametrize("preset,w,h,degrees", [
    ("webots-default", 1280, 720, 80.21409), ("imx708-standard", 1920, 1080, 66),
    ("imx708-wide-720p", 1280, 720, 102), ("imx708-wide-864p", 1536, 864, 102),
    ("imx708-wide-1080p", 1920, 1080, 102), ("imx708-wide-3mp", 2304, 1296, 102),
])
def test_mock_geometry_and_calibration(preset, w, h, degrees):
    from trac_phase3.cameras.webots import calibration
    cfg = load_config(profile="webots", camera_profile=preset)
    k, distortion, width, height, _ = calibration(cfg, lambda *args: args)
    assert (width, height) == (w, h) and not distortion.any()
    assert np.degrees(cfg["camera_fov_rad"]) == pytest.approx(degrees)
    assert k[0, 0] == pytest.approx(w / (2 * np.tan(np.radians(degrees) / 2)))
    assert k[0, 0] == k[1, 1] and k[0, 2] == (w - 1) / 2


def test_mock_is_explicit_and_never_applies_to_pi(monkeypatch):
    monkeypatch.setenv("TRAC_CAMERA_PROFILE", "imx708-wide-1080p")
    assert load_config(profile="webots")["camera_width"] == 1920
    assert load_config(profile="webots", camera_profile="webots-default")["camera_width"] == 1280
    assert "camera_profile" not in load_config(profile="pi-sensors")
    for profile, name in (("webots", "unknown"), ("webots", "imx708-wide-native"),
                          ("pi-sensors", "imx708-wide-1080p"), ("laptop", "imx708-standard")):
        with pytest.raises(ValueError):
            load_config(profile=profile, camera_profile=name)


def test_hardware_requires_explicit_profile():
    cfg = load_config(profile="laptop")
    assert cfg["actuator"] == "simulated"
    with pytest.raises(ValueError):
        build(dict(cfg, actuator="uart"), Queue(1))
    cfg = load_config(profile="pi-uart")
    with pytest.raises(ValueError):
        build(dict(cfg, strict_rearm=False), Queue(1))
    with pytest.raises(ValueError):
        UART(cfg).connect()


def test_pi_rearm_and_access():
    cfg = load_config(profile="pi-sensors")
    e = DecisionEngine(cfg, {"voice": 1.5, "tracking": .6})

    def cycle(t, intent=None, **changes):
        obs = track(t)
        payload = replace(obs.payload, frame_seq=round(100*t), center_error=0., stable_tag_pose=True)
        events = [replace(obs, payload=replace(payload, **changes))]
        if intent:
            events.append(say(intent, t))
        return e.decide(events, health(t), {}, True, t, ActuatorFeedback(t, 2, 3, True, False))

    stopped(cycle(10.))
    assert cycle(10.1, Intent.FOLLOW).motion_authorized
    stopped(cycle(10.2, tag_visible=False))
    stopped(cycle(10.3))
    assert cycle(10.4, Intent.FOLLOW).motion_authorized
    stopped(cycle(10.5, identity_conflict=True))
    stopped(cycle(10.6))
    d = cycle(10.7, Intent.OPEN_CHASSIS)
    assert d.drawer.action.value == "HOLD" and not d.compartment


def test_feedback_inhibits():
    e = DecisionEngine(load_config(profile="pi-sensors"), {"voice": 1.5, "tracking": .6})
    fb = ActuatorFeedback(10., 1, 3, True, False)
    for change in (dict(enabled=True), dict(fault=True), dict(emergency=True), dict(bench=False),
                   dict(ir_blocked=True), dict(sensors=(CompartmentSensor("ENGINE", "switch"),))):
        assert e.drawers.observe(replace(fb, **change), 10.1)


class Request:
    released = False

    def get_metadata(self):
        return dict(SensorTimestamp=999999000, ExposureTime=1000)

    def make_array(self, name):
        return np.full((480, 640, 3), (1, 2, 3), dtype=np.uint8)

    def release(self):
        self.released = True


def test_capture_timestamp_format_and_release(monkeypatch):
    assert capture_time(900000000, 2000, 1000000000, 10.) == pytest.approx(9.898)
    import time
    monkeypatch.setattr(time, "CLOCK_BOOTTIME", 7, raising=False)
    monkeypatch.setattr(time, "clock_gettime_ns", lambda _: 1000000000, raising=False)
    req = Request()
    camera = PiCamera(load_config(profile="pi-sensors"))
    camera.device = type("Fake", (), {"capture_request": lambda self: req})()
    assert camera.capture(1).image[0, 0].tolist() == [1, 2, 3]
    assert req.released
    req.released = False
    with pytest.raises(RuntimeError):
        camera.capture(2)
    assert req.released
    camera.last_sensor = 0
    camera.size = (200, 100)
    with pytest.raises(RuntimeError):
        camera.capture(3)


class Frozen(Worker):
    def __init__(self, cfg, frames):
        super().__init__("voice", .12)

    def run(self):
        self.emit()
        sleep(10)


class Crashed(Frozen):
    def run(self):
        import os
        os._exit(5)


@pytest.mark.parametrize("factory", [Frozen, Crashed])
def test_process_failure_and_restart(factory):
    worker = ProcessWorker("voice", factory, {"voice_ttl_s": .12})
    worker.start()
    try:
        wait_for(lambda: worker.health().state in (State.FAULT, State.STALE))
        worker.stop()
        worker.start()
        assert worker.health().restarts == 1 and not worker.poll_events()
    finally:
        worker.stop()


class Loopback:
    def __init__(self, *args, **kwargs):
        self.sent = []
        self.lost = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def write(self, line):
        self.sent.append(decode(line))
        return len(line)

    def read(self, size):
        if self.lost:
            return b""
        return replace(self.sent[-1], kind=ACK, token=len(self.sent)).encode()


def test_uart_link_loss():
    port = Loopback()
    output = UART({"serial_port": "test"}, lambda *a, **kw: port)
    output.connect()
    try:
        wait_for(lambda: output.health().state == State.HEALTHY)
        assert [x.kind for x in port.sent[:2]] == [HELLO, STOP]
        output.apply(ActuatorCommand(3, .2, .1, monotonic()+.29))
        wait_for(lambda: any(m.kind == REQUEST for m in port.sent))
        output.stop()
        wait_for(lambda: port.sent[-1].kind == STOP)
        port.lost = True
        wait_for(lambda: output.health().state == State.FAULT)
    finally:
        output.close()


def test_packet_integrity_and_deadline():
    cmd = ActuatorCommand(4, .1, .01, 12.)
    assert request(cmd, 7, 2, 6, 12.).kind == STOP
    assert request(cmd, 7, 2, 6, 11.8).lease_ms == 150
    data = Packet(HELLO, 8).encode()
    for line in (data[:-1], data[:4]+b"ff"+data[6:]):
        with pytest.raises(ValueError):
            decode(line)


def test_microphone_block_timestamp_and_overflow():
    from src.audio_input import AudioCapture
    from types import SimpleNamespace
    mic = AudioCapture(timed_blocks=1)
    timing = SimpleNamespace(currentTime=5., inputBufferAdcTime=4.7)
    mic._callback(bytes(3200), 1600, timing, None)
    mic._callback(bytes(3200), 1600, timing, None)
    stamp, data = mic.chunks.get_nowait()
    assert monotonic() - stamp >= .299 and len(data) == 3200
    assert mic.dropped_chunks == 1
    mic._callback(bytes(3200), 1600, timing, True)
    assert mic.chunks.empty() and mic.dropped_chunks == 2


def test_pi_profile_startup_fault_has_zero_output(tmp_path):
    from trac_phase3.runtime import SupervisorRuntime
    cfg = dict(load_config(profile="pi-sensors"), pi_calibration=tmp_path/"missing.json",
               phase1_root=tmp_path/"no_voice_package")
    runtime = SupervisorRuntime(cfg)
    runtime.start()
    try:
        def failed():
            snapshot, _ = runtime.read()
            if snapshot:
                stopped(snapshot[0])
                return all(snapshot[1][name].state == State.FAULT for name in ("tracking", "voice"))
        wait_for(failed)
        assert runtime.output.command.forward_mps == 0.
        assert not runtime.preview
    finally:
        runtime.close()
