"""Independent control telemetry and latest-only camera wire formats."""
from struct import Struct
from math import pi
from time import monotonic
from .contracts import (bounded, number, COMPARTMENTS, DrawerAction, DrawerCommand,
                        DrawerFeedback, HOLD)
from .compartment_controller import valid_command
from .geometry import differential_wheel_speeds

# CAM2 appends capability, stationary, fault, applied action ID and three extensions.
FRAME = Struct("!4sQdHHdIBBBQddd")
FRAME_POSE = Struct("!ddd")
# CMD2 appends action ID, action, compartment number and target extension.
REPLY = Struct("!4sQQdddQBBd")
TELEMETRY = Struct("!4sQdBBBQddd")
TELEMETRY_WITH_YAW = Struct("!4sQdBBBQdddd")
TELEMETRY_WITH_POSITION = Struct("!4sQdBBBQdddddd")
TELEMETRY_LAYOUTS = {b"ACT1": TELEMETRY, b"ACT2": TELEMETRY_WITH_YAW,
                     b"ACT3": TELEMETRY_WITH_POSITION}
CAMERA_ACK = Struct("!4sQ")
CHANNEL = Struct("!4sQ")
ACTIONS = (DrawerAction.HOLD, DrawerAction.OPEN, DrawerAction.CLOSE)
NAMES = ("", *COMPARTMENTS)
RADIUS, TRACK, LEASE = .10, .48, .30
ZERO = (0., 0.)


def receive(sock, size, deadline):
    if size >= 1024 * 1024:
        data = bytearray(size)
        remaining = memoryview(data)
        while remaining:
            timeout = deadline - monotonic()
            if timeout <= 0:
                raise TimeoutError("packet deadline expired")
            sock.settimeout(timeout)
            count = sock.recv_into(remaining)
            if not count:
                raise ConnectionError("peer closed")
            remaining = remaining[count:]
        return data
    data = bytearray()
    while len(data) < size:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("packet deadline expired")
        sock.settimeout(remaining)
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("peer closed")
        data.extend(chunk)
    return bytes(data)


def pack_frame(seq, stamp, w, h, fov, size, feedback, magic=b"CAM2"):
    header = FRAME.pack(magic, seq, stamp, w, h, fov, size, feedback.supported,
                        feedback.stationary, feedback.fault, feedback.applied_id, *feedback.positions)
    if magic == b"CAM4":
        return header + FRAME_POSE.pack(*feedback.position_xy, feedback.yaw_rad)
    return header


def unpack_capture_pose(packet):
    x, y, yaw = FRAME_POSE.unpack(packet)
    if not all(number(v) for v in (x, y, yaw)) or abs(yaw) > pi:
        raise ValueError("Invalid camera capture pose")
    return x, y, yaw


def unpack_frame(packet):
    magic, seq, stamp, w, h, fov, size, support, still, fault, applied, *positions = FRAME.unpack(packet)
    if (magic not in (b"CAM2", b"CAM3", b"CAM4") or max(support, still, fault) > 1
            or any(not number(x) or x < 0 for x in positions)):
        raise ValueError("Invalid actuator feedback")
    feedback = DrawerFeedback(stamp, tuple(positions), bool(still), applied, bool(fault), bool(support))
    return seq, stamp, w, h, fov, size, feedback


def pack_reply(seq, cmd, now):
    if cmd.expires <= now:
        return REPLY.pack(b"CMD2", seq, 0, now + .25, 0., 0., 0, 0, 0, 0.)
    d = cmd.drawer
    return REPLY.pack(b"CMD2", seq, cmd.decision_id, cmd.expires, cmd.forward_mps, cmd.turn_rps,
                      d.action_id, ACTIONS.index(d.action), NAMES.index(d.compartment), d.target_m)


def decode_reply(packet, expected, now, travel=.27, allow_expired=False):
    magic, seq, decision, expiry, v, w, aid, action, index, target = REPLY.unpack(packet)
    if (magic != b"CMD2" or seq != expected or not number(expiry)
            or not (expiry <= now + LEASE and (now < expiry or allow_expired)) or not bounded(v, w) or (not decision and (v or w))
            or index >= len(NAMES) or action >= len(ACTIONS) or aid > decision):
        raise ValueError("invalid or expired supervisor command")
    drawer = DrawerCommand(ACTIONS[action], NAMES[index], aid, target)
    if not valid_command(drawer, travel) or (drawer != HOLD and (v or w)):
        raise ValueError("invalid drawer command or simultaneous wheel motion")
    if expiry <= now:
        return now, ZERO, HOLD, decision
    return expiry, differential_wheel_speeds(v, w, RADIUS, TRACK), drawer, decision


def pack_telemetry(seq, fb):
    if fb.position_xy is not None:
        return TELEMETRY_WITH_POSITION.pack(b"ACT3", seq, fb.timestamp, fb.supported, fb.stationary,
                                            fb.fault, fb.applied_id, *fb.positions, fb.yaw_rad, *fb.position_xy)
    if fb.yaw_rad is not None:
        return TELEMETRY_WITH_YAW.pack(b"ACT2", seq, fb.timestamp, fb.supported, fb.stationary,
                                       fb.fault, fb.applied_id, *fb.positions, fb.yaw_rad)
    return TELEMETRY.pack(b"ACT1",seq,fb.timestamp,fb.supported,fb.stationary,fb.fault,
                          fb.applied_id,*fb.positions)


def unpack_telemetry(packet):
    layout = TELEMETRY_LAYOUTS.get(packet[:4])
    if layout is None:
        raise ValueError("Unknown actuator telemetry")
    magic,seq,stamp,support,still,fault,applied,*data = layout.unpack(packet)
    positions = tuple(data[:3])
    yaw = data[3] if magic != b"ACT1" else None
    xy = tuple(data[4:]) if magic == b"ACT3" else None
    if (not number(stamp) or max(support,still,fault)>1
            or yaw is not None and (not number(yaw) or abs(yaw) > pi)
            or xy is not None and not all(number(v) for v in xy)
            or any(not number(x) or x < 0 for x in positions)):
        raise ValueError("Invalid actuator telemetry")
    return seq,DrawerFeedback(stamp,positions,bool(still),applied,bool(fault),bool(support),yaw,xy)
