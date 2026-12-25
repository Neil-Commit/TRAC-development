from dataclasses import replace
from queue import Queue
from threading import Thread
from time import monotonic
from types import SimpleNamespace

import pytest

from drawers import Drawers, CLOSED_X
from trac_bridge import Link
from trac_phase3.actuators.webots import Webots
from trac_phase3.contracts import (ActuatorCommand, DrawerAction, DrawerCommand, DrawerFeedback,
                                   HOLD, State)
from trac_phase3.registry import load_config
from trac_phase3.wire import ZERO, REPLY, decode_reply, pack_reply
from test_io import wait_for


OPEN = DrawerCommand(DrawerAction.OPEN, "ENGINE", 3, .27)


class Field:
    def __init__(self):
        self.xyz = [CLOSED_X, 0., .35]

    def getField(self, key):
        return self

    def getSFVec3f(self):
        return self.xyz.copy()

    def setSFVec3f(self, xyz):
        self.xyz = xyz

    def setSFColor(self, color):
        self.color = color


class Body:
    def __init__(self):
        self.t = 0.
        self.velocity = [0.] * 6
        self.fields = {}

    def getSelf(self):
        return self

    def getTime(self):
        return self.t

    def getVelocity(self):
        return self.velocity

    def getField(self, key):
        return SimpleNamespace(getSFString=lambda: "TRAC cabinet")

    def getFromDef(self, key):
        return self.fields.setdefault(key, Field())


def test_rocking_body_and_restarted_bridge_read_actual_extension():
    robot = Body()
    cfg = load_config()["compartments"]
    drawers = Drawers(robot, cfg)
    robot.t = .3
    robot.velocity[4] = .1
    assert not drawers.measure(.3).stationary
    robot.velocity[4] = 0.
    robot.t = .4
    assert not drawers.measure(.4).stationary
    robot.t = .5
    fb = drawers.measure(.5)
    assert fb.stationary
    assert not drawers.step(fb, OPEN, .1)
    assert drawers.measure(.6).positions == (.015, 0., 0.)
    restarted = Drawers(robot, cfg)
    fb = restarted.measure(.7)
    assert not restarted.step(fb, HOLD, 1.)
    assert restarted.measure(.8).positions == fb.positions
    assert not restarted.step(fb, replace(OPEN, compartment="CHASSIS"), .1)
    assert restarted.measure(.9).positions == fb.positions


def test_manual_extensions_and_invalid_feedback_block_wheels():
    robot = Body()
    drawers = Drawers(robot, load_config()["compartments"])
    robot.fields["TOP_DRAWER"].xyz[0] -= .1
    robot.fields["BOTTOM_DRAWER"].xyz[0] -= .1
    fb = drawers.measure(2.)
    assert fb.fault and not drawers.step(fb, HOLD, .1)


@pytest.mark.parametrize("index,value", [(0, b"CMD1"), (2, 0), (4, .1), (5, .5), (6, 8),
                                          (7, 4), (8, 0), (8, 4), (9, .31), (9, float("nan"))])
def test_bad_drawer_packets(index, value):
    fields = [b"CMD2", 4, 5, 10.2, 0., 0., 3, 1, 1, .27]
    fields[index] = value
    with pytest.raises(ValueError):
        decode_reply(REPLY.pack(*fields), 4, 10.)


def test_expired_command_never_reverses_or_closes():
    cmd = ActuatorCommand(4, 0., 0., 10., OPEN)
    _, rates, drawer, _ = decode_reply(pack_reply(9, cmd, 10.), 9, 10.)
    assert rates == ZERO and drawer == HOLD


def test_live_feedback_and_link_watchdog():
    cfg = dict(load_config(), port=0, camera_width=2, camera_height=2)
    server = Webots(cfg, Queue(1))
    server.connect()
    link = Link(server.server.getsockname())
    thread = Thread(target=link.run, daemon=True)
    thread.start()

    def send(seq, positions):
        now = monotonic()
        link.send((seq, now, 2, 2, 1.4, bytes(16), DrawerFeedback(now, positions, True)))

    try:
        send(1, (0., 0., 0.))
        wait_for(lambda: server.health().state == State.HEALTHY)
        server.apply(ActuatorCommand(3, 0., 0., monotonic()+.26, OPEN))
        send(2, (.05, 0., 0.))
        wait_for(lambda: link.command(monotonic()) == (ZERO, OPEN))
        assert server.feedback().positions == (.05, 0., 0.)
        assert link.command(monotonic()+.31) == (ZERO, HOLD)
        server.stop()
        send(3, (.06, 0., 0.))
        wait_for(lambda: link.command(monotonic()) == (ZERO, HOLD))
        server.apply(ActuatorCommand(7, 0., 0., monotonic()+.26, OPEN))
        send(4, (.06, 0., 0.))
        wait_for(lambda: not link.connected)
        assert link.command(monotonic()) == (ZERO, HOLD)
    finally:
        link.done.set()
        thread.join(2)
        server.close()


def test_webcam_drawers_advance_and_hold_without_webots(monkeypatch):
    from trac_phase3.actuators import simulated
    now = 10.
    monkeypatch.setattr(simulated, "monotonic", lambda: now)
    output = simulated.Simulated(load_config(), None)
    output.connect()
    output.apply(ActuatorCommand(3, 0., 0., 10.25, OPEN))
    now += .1
    assert output.feedback().positions[0] == pytest.approx(.015)
    output.stop()
    now += .1
    assert output.feedback().positions[0] == pytest.approx(.015)
    output.apply(ActuatorCommand(4, 0., 0., 10.45, DrawerCommand(DrawerAction.CLOSE, "ENGINE", 4)))
    now += .2
    assert output.feedback().positions == (0., 0., 0.)
