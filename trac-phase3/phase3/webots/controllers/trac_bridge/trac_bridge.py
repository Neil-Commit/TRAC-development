"""Webots controller: camera frames to supervisor and supervisor-only wheel commands."""
import json
import os
import math
from pathlib import Path
from queue import Queue, Empty, Full
import socket
import sys
from threading import Thread, Event
from time import monotonic

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from trac_phase3.wire import FRAME, REPLY, ZERO, receive, decode_reply


class Link:
    """One request in flight at a time. Only the stepping thread touches Webots devices."""

    def __init__(self, address):
        self.address = address
        self.frames, self.done = Queue(1), Event()
        self.output = (0., ZERO)

    def speeds(self, now):
        expiry, rates = self.output
        return rates if now < expiry else ZERO

    def send(self, frame):
        try:
            self.frames.put_nowait(frame)
        except Full:
            try:
                self.frames.get_nowait()
            except Empty:
                pass
            self.frames.put_nowait(frame)

    def run(self):
        while not self.done.is_set():
            try:
                with socket.create_connection(self.address, timeout=.25) as conn:
                    while not self.done.is_set():
                        try:
                            seq, stamp, w, h, fov, image = self.frames.get(timeout=.1)
                        except Empty:
                            continue
                        if monotonic() - stamp >= .25:
                            self.output = (0., ZERO)
                            continue
                        conn.settimeout(.20)
                        conn.sendall(FRAME.pack(b"CAM1", seq, stamp, w, h, fov, len(image)) + image)
                        packet = receive(conn, REPLY.size, stamp + .30)
                        self.output = decode_reply(packet, seq, monotonic())
            except Exception as exc:
                self.output = (0., ZERO)
                print("Webots stopped", exc, flush=True)
                self.done.wait(.5)


def main() -> None:
    from controller import Supervisor
    robot = Supervisor()
    step = int(robot.getBasicTimeStep())
    motors = [robot.getDevice(side + " wheel motor") for side in ("left", "right")]
    for motor in motors:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.)
    cfg = json.loads((ROOT / "config/supervisor.json").read_text(encoding="utf-8"))
    if cfg["host"] != "127.0.0.1":
        raise ValueError("Local supervisor required")
    link = Link((cfg["host"], cfg["port"]))
    try:
        camera = robot.getDevice("camera")
        camera.enable(step)
        actor = robot.getFromDef("MECHANIC").getField("translation")
        if os.environ.get("TRAC_RENDER_TRIAL") == "1":
            from trials import capture
            capture(robot, camera, actor, step)
            return
        Thread(target=link.run, daemon=True).start()
        seq = 0
        trial = os.environ.get("TRAC_DRIVE_TRIAL") == "1"
        transitions = []
        if trial:
            height = float(os.environ.get("TRAC_TRIAL_HEIGHT", "1"))
            robot.getFromDef("MOUNT").getField("translation").setSFVec3f([.28, 0., height])
        started = monotonic()
        last_moving = None
        while robot.step(step) != -1:
            t = robot.getTime()
            actor.setSFVec3f([2.55, 0., 0.] if trial else
                             [2.35 + .50 * math.sin(t * .3), .25 * math.sin(t * .55), 0.])
            stamp = monotonic()
            image = camera.getImage()
            if image is None:
                raise RuntimeError("Camera unavailable")
            seq += 1
            link.send((seq, stamp, camera.getWidth(), camera.getHeight(), camera.getFov(), bytes(image)))
            for motor, rate in zip(motors, link.speeds(monotonic())):
                motor.setVelocity(rate)
            if trial:
                rates = tuple(m.getVelocity() for m in motors)
                moving = rates != ZERO
                if moving != last_moving:
                    transitions.append(moving)
                    print("TRIAL Webots wheel targets", rates, "x", robot.getSelf().getPosition()[0], flush=True)
                    last_moving = moving
                if monotonic() - started > 14:
                    required = 3 if os.environ.get("TRAC_APPROACH_TRIAL") == "1" else 5
                    passed = len(transitions) >= required and not transitions[0] and not moving
                    print("TRIAL wheel sequence", transitions, "passed", passed, flush=True)
                    robot.simulationQuit(0 if passed else 1)
                    return
    finally:
        link.done.set()
        for motor in motors:
            try:
                motor.setVelocity(0.)
            except Exception as exc:
                print("Motor stop failed", exc)


if __name__ == "__main__":
    main()
