"""Bench protocol v1. Commands carry requested velocities, never a motor enable."""
from dataclasses import dataclass, astuple
from struct import Struct
from zlib import crc32

HELLO, STOP, REQUEST, ACK = 1, 2, 3, 4
BENCH, ESTOP, FAULT, IR_BLOCKED, ENABLED = 1, 2, 4, 8, 16
BODY = Struct("<BBIIIIhhHH")
CRC = Struct("<I")
LINE_SIZE = (BODY.size + CRC.size) * 2 + 1
LEASE_MS = 150


@dataclass(frozen=True)
class Packet:
    kind: int
    session: int
    seq: int = 0
    token: int = 0
    decision: int = 0
    mm_s: int = 0
    mrad_s: int = 0
    lease_ms: int = 0
    flags: int = BENCH

    def encode(self):
        data = BODY.pack(1, *astuple(self))
        return (data + CRC.pack(crc32(data))).hex().encode("ascii") + b"\n"


def decode(line):
    if len(line) != LINE_SIZE or not line.endswith(b"\n"):
        raise ValueError("Truncated UART packet")
    raw = bytes.fromhex(line[:-1].decode("ascii"))
    data = raw[:BODY.size]
    if len(raw) != BODY.size + 4 or raw[BODY.size:] != CRC.pack(crc32(data)):
        raise ValueError("UART CRC failed")
    version, *fields = BODY.unpack(data)
    if version != 1 or fields[0] not in (HELLO, STOP, REQUEST, ACK):
        raise ValueError("Unknown UART protocol")
    return Packet(*fields)
