"""Webots controller: camera frames to supervisor; supervisor-only wheel commands."""
from controller import Supervisor
import json
import math
import socket
import struct
import time

HOST = "127.0.0.1"
PORT = 8765
FRAME = struct.Struct("!4sQdHHI")
WHEEL_RADIUS_M = 0.10
TRACK_WIDTH_M = 0.48
COMMAND_TTL_S = 0.30
MAX_FORWARD_MPS = 0.50
MAX_TURN_RPS = 1.0


def wheel_rates(v, w):
    return ((v - w * TRACK_WIDTH_M / 2) / WHEEL_RADIUS_M,
            (v + w * TRACK_WIDTH_M / 2) / WHEEL_RADIUS_M)


def stop(left, right):
    left.setVelocity(0.0)
    right.setVelocity(0.0)


def main():
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    camera = robot.getDevice("camera")
    left = robot.getDevice("left wheel motor")
    right = robot.getDevice("right wheel motor")
    left.setPosition(float("inf")); right.setPosition(float("inf")); stop(left, right)
    camera.enable(timestep)
    mechanic = robot.getFromDef("MECHANIC")
    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)
    position = mechanic.getField("translation") if mechanic else None
    sock = None
    rx = bytearray()
    seq = 0
    last_command = 0.0
    print("TRAC bridge armed at zero wheel speed; waiting for local supervisor")
    while robot.step(timestep) != -1:
        keys = set()
        key = keyboard.getKey()
        while key != -1:
            keys.add(key & 0xffff)
            key = keyboard.getKey()
        dx = int(ord("W") in keys) - int(ord("S") in keys)
        dy = int(ord("A") in keys) - int(ord("D") in keys)
        if position and (dx or dy):
            x, y, z = position.getSFVec3f()
            step = 0.45 * timestep / 1000 / math.hypot(dx, dy)
            position.setSFVec3f([max(-3.6, min(3.6, x + dx * step)),
                                 max(-2.6, min(2.6, y + dy * step)), z])
        if sock is None:
            stop(left, right)
            try:
                sock = socket.create_connection((HOST, PORT), timeout=0.4)
                sock.settimeout(0.15)
                rx.clear()
                print("Supervisor connected; wheels remain zero until FOLLOW is accepted")
            except OSError:
                continue
        image = camera.getImage()
        if image is None:
            stop(left, right)
            continue
        width, height = camera.getWidth(), camera.getHeight()
        raw = bytes(image)
        seq += 1
        try:
            sock.sendall(FRAME.pack(b"TRCF", seq, time.monotonic(), width, height, len(raw)) + raw)
            # One request in flight at a time: no camera backlog in TCP. Bridge watchdog still applies.
            deadline = time.monotonic() + COMMAND_TTL_S
            line = None
            while time.monotonic() < deadline:
                if b"\n" in rx:
                    line, _, tail = rx.partition(b"\n")
                    rx = bytearray(tail)
                    break
                try:
                    chunk = sock.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    raise ConnectionError("supervisor disconnected")
                rx.extend(chunk)
                if len(rx) > 8192:
                    raise ValueError("oversized supervisor response")
            if line is None:
                stop(left, right)
                last_command = 0.0
                continue
            command = json.loads(line.decode("utf-8"))
            if command.get("kind") != "wheel" or time.monotonic() - float(command["sent_at"]) > COMMAND_TTL_S:
                raise ValueError("invalid or stale wheel command")
            v, w = float(command["forward_mps"]), float(command["turn_rps"])
            if not (math.isfinite(v) and math.isfinite(w)) or abs(v) > MAX_FORWARD_MPS or abs(w) > MAX_TURN_RPS:
                raise ValueError("wheel command outside configured limits")
            if time.monotonic() - float(command["sent_at"]) > COMMAND_TTL_S:
                stop(left, right)
            else:
                lrate, rrate = wheel_rates(v, w)
                left.setVelocity(lrate); right.setVelocity(rrate)
                last_command = time.monotonic()
        except Exception as exc:
            stop(left, right)
            print("Bridge fail-safe stop:", exc)
            try: sock.close()
            except OSError: pass
            sock = None
            last_command = 0.0
        if last_command and time.monotonic() - last_command > COMMAND_TTL_S:
            stop(left, right)
            last_command = 0.0
    stop(left, right)
    if sock:
        sock.close()


if __name__ == "__main__":
    main()
