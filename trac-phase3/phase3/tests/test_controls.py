from dataclasses import replace
from queue import Queue
from time import monotonic
import socket

import cv2
import numpy as np
import pytest

from mechanic import move, Mechanic
from trac_phase3.cameras.webots import decode_image, encode_image
from trac_phase3.actuators.webots import Webots
from trac_phase3.contracts import DrawerFeedback, State
from trac_phase3.registry import load_config
from trac_phase3.wire import FRAME, REPLY, receive, pack_frame, decode_reply, ZERO
from test_io import wait_for


def test_compressed_frame_is_lossless():
    image = np.zeros((720, 1280, 4), dtype=np.uint8)
    image[100:600, 100:900, :3] = (21, 45, 180)
    encoded = encode_image(image.tobytes(), 1280, 720)
    assert len(encoded) < len(image.tobytes()) / 10
    assert np.array_equal(decode_image(encoded, 1280, 720), image[:, :, :3])
    with pytest.raises(ValueError):
        decode_image(encoded, 320, 240)


def test_expired_frame_stops_without_reconnect():
    cfg = dict(load_config(), port=0, camera_width=16, camera_height=16)
    frames = Queue(1)
    server = Webots(cfg, frames)
    server.connect()
    try:
        with socket.create_connection(server.server.getsockname(), timeout=1) as client:
            def exchange(seq, stamp):
                image = encode_image(bytes(16*16*4), 16, 16)
                fb = DrawerFeedback(stamp, supported=False)
                client.sendall(pack_frame(seq, stamp, 16, 16, 1.4, len(image), fb, b"CAM3") + image)
                reply = receive(client, REPLY.size, monotonic()+.5)
                return decode_reply(reply, seq, monotonic())[1]
            assert exchange(1, monotonic()-.4) == ZERO
            assert frames.empty()
            assert exchange(2, monotonic()) == ZERO
            wait_for(lambda: server.health().state == State.HEALTHY)
            assert server.epoch == 0
            assert decode_image(frames.get_nowait()[-1], 16, 16).shape == (16, 16, 3)
    finally:
        server.close()


def test_mechanic_controls_and_no_keys():
    pos = [2.35, 0., 0.]
    assert move(pos, 0., set(), .1) == (pos, 0.)
    for key, index, direction in [("W",0,1),("S",0,-1),("A",1,1),("D",1,-1)]:
        after, _ = move(pos, 0., {ord(key)}, .1)
        assert (after[index]-pos[index])*direction > 0
        assert after[2] == 0.
    assert move(pos, 0., {ord("Q")}, .1)[1] > 0
    assert move(pos, 0., {ord("E")}, .1)[1] < 0
    assert move(pos, 0., {ord("W"), ord("S")}, .1) == (pos,0.)
    assert move([4.,3.,0.], 0., {ord("W"),ord("A")}, .1)[0] == [4.,3.,0.]


def test_dropped_frame_does_not_erase_healthy_feedback_or_follow():
    from trac_phase3.arbiter import DecisionEngine
    from test_supervisor import health, track, say
    from trac_phase3.contracts import Intent, ActuatorCommand
    from time import sleep
    cfg = dict(load_config(), port=0, camera_width=16, camera_height=16)
    server = Webots(cfg, Queue(1))
    server.connect()
    engine = DecisionEngine(cfg, {"tracking": .6, "voice": 1.5})
    try:
        with socket.create_connection(server.server.getsockname(), timeout=1) as client:
            def exchange(seq, age=0):
                stamp = monotonic()-age
                image = encode_image(bytes(16*16*4),16,16)
                fb = DrawerFeedback(stamp, stationary=True)
                client.sendall(pack_frame(seq,stamp,16,16,1.4,len(image),fb,b"CAM3")+image)
                return decode_reply(receive(client,REPLY.size,monotonic()+.5),seq,monotonic())[1]
            def decide(events):
                actuator = server.health()
                feedback = server.feedback()
                now = monotonic()
                h = health(now)
                h["actuator"] = actuator
                d = engine.decide(events,h,{},actuator.state==State.HEALTHY,now,feedback)
                server.apply(ActuatorCommand.from_decision(d))
                return d
            exchange(1)
            decide([track(monotonic())])
            sleep(.02)
            assert decide([track(monotonic()),say(Intent.FOLLOW,monotonic())]).motion_authorized
            previous = server.feedback()
            assert exchange(2,.4) == ZERO
            assert server.health().state == State.HEALTHY
            assert server.feedback() is previous
            assert server.feedback().timestamp == previous.timestamp
            assert decide([track(monotonic())]).motion_authorized
            assert exchange(3) != ZERO
            sleep(.51)
            stopped = decide([track(monotonic())])
            assert not stopped.motion_authorized and not engine.state.follow
            assert "Following stopped:" in engine.state.response
    finally:
        server.close()
