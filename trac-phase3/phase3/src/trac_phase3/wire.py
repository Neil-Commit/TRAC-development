"""One outstanding image per connection, one correlated command per image."""
from struct import Struct
from time import monotonic
from .contracts import bounded, number
from .geometry import differential_wheel_speeds

FRAME = Struct("!4sQdHHdI")  # magic, sequence, capture monotonic, width, height, FOV, bytes
REPLY = Struct("!4sQQddd")   # magic, sequence, decision ID, expiry, linear and angular velocity
RADIUS, TRACK, LEASE = .10, .48, .30
ZERO = (0., 0.)


def receive(sock, size, deadline):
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


def decode_reply(packet, expected, now):
    magic, seq, decision, expiry, v, w = REPLY.unpack(packet)
    if (magic != b"CMD1" or seq != expected or not number(expiry)
            or not now < expiry <= now + LEASE or not bounded(v, w) or (not decision and (v or w))):
        raise ValueError("invalid or expired supervisor command")
    return expiry, differential_wheel_speeds(v, w, RADIUS, TRACK)
