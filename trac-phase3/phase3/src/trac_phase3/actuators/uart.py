"""One outstanding receiver challenge. A separate I/O thread owns the serial port."""
from secrets import randbits
from threading import Thread, Event, Lock
from time import monotonic
from ..contracts import ActuatorCommand, ActuatorFeedback, HOLD, State, WorkerHealth, bounded, number
from ..uart_protocol import (Packet, HELLO, STOP, REQUEST, ACK, BENCH, ESTOP, FAULT,
                             IR_BLOCKED, ENABLED, LINE_SIZE, LEASE_MS, decode)


def request(command, session, seq, token, now):
    if (isinstance(command, ActuatorCommand) and command.drawer == HOLD
            and type(command.decision_id) is int and 0 < command.decision_id < 2**32
            and number(command.expires) and now < command.expires <= now + .301
            and bounded(command.forward_mps, command.turn_rps)):
        remaining = min(LEASE_MS, int(1000 * (command.expires - now)))
        if remaining > 0 and (command.forward_mps or command.turn_rps):
            return Packet(REQUEST, session, seq, token, command.decision_id,
                          round(command.forward_mps * 1000), round(command.turn_rps * 1000), remaining)
    return Packet(STOP, session, seq, token)


class UART:
    def __init__(self, cfg, port_factory=None):
        self.port_name = cfg["serial_port"]
        self.factory = port_factory
        self.lock, self.done, self.urgent = Lock(), Event(), Event()
        self.command = self.latest = None
        self.error = "Waiting for stopped bench controller"
        self.last_id = 0

    def connect(self):
        if not self.port_name:
            raise ValueError("Set serial_port in pi-uart.json for the output-disabled bench")
        if self.factory is None:
            from serial import Serial
            self.factory = Serial
        self.thread = Thread(target=self._run, name="uart", daemon=True)
        self.thread.start()

    def health(self):
        with self.lock:
            fb = self.latest
            if self.error:
                return WorkerHealth(State.FAULT if self.done.is_set() else State.STARTING, 0., self.error)
            if fb is None or monotonic() - fb.timestamp >= .15:
                return WorkerHealth(State.STALE, 0., "ESP32 acknowledgement expired")
            return WorkerHealth(State.HEALTHY, fb.timestamp)

    def feedback(self):
        with self.lock:
            return self.latest

    def apply(self, command):
        with self.lock:
            old = self.command
            if (self.error or not self.latest or monotonic() - self.latest.timestamp >= .15
                    or not isinstance(command, ActuatorCommand) or type(command.decision_id) is not int
                    or command.decision_id <= self.last_id or command.drawer != HOLD):
                self.command = None
            else:
                self.last_id = command.decision_id
                self.command = command
            if old and (old.forward_mps or old.turn_rps) and (
                    not self.command or not (self.command.forward_mps or self.command.turn_rps)):
                self.urgent.set()

    def stop(self):
        with self.lock:
            self.command = None
        self.urgent.set()

    def _exchange(self, port, packet):
        start = monotonic()
        if port.write(packet.encode()) != LINE_SIZE:
            raise IOError("Short serial write")
        reply = decode(port.read(LINE_SIZE))
        if (monotonic() - start >= .1 or reply.kind != ACK or reply.session != packet.session
                or reply.seq != packet.seq or not reply.token or reply.token == packet.token
                or reply.decision != packet.decision or reply.flags & ~31 or not reply.flags & BENCH
                or reply.flags & ENABLED or (reply.mm_s, reply.mrad_s) != (packet.mm_s, packet.mrad_s)):
            raise ValueError("Invalid or late bench acknowledgement")
        return reply

    def _run(self):
        try:
            with self.factory(self.port_name, 115200, timeout=.075, write_timeout=.02) as port:
                if hasattr(port, "reset_input_buffer"):
                    if self.done.wait(2.):
                        return
                    port.reset_input_buffer()
                session = randbits(32) or 1
                hello = self._exchange(port, Packet(HELLO, session))
                token, seq = hello.token, 0
                while True:
                    start = monotonic()
                    self.urgent.clear()
                    closing = self.done.is_set()
                    with self.lock:
                        command = None if closing else self.command
                    seq += 1
                    packet = request(command, session, seq, token, start)
                    reply = self._exchange(port, packet)
                    token = reply.token
                    flags = reply.flags
                    fb = ActuatorFeedback(start, session, seq, True, False,
                                          emergency=bool(flags & ESTOP), fault=bool(flags & FAULT),
                                          ir_blocked=True if flags & IR_BLOCKED else None)
                    with self.lock:
                        self.latest, self.error = fb, ""
                    if flags != BENCH:
                        raise RuntimeError("ESP32 reported safety inhibit")
                    if closing:
                        return
                    self.urgent.wait(max(0., start + .05 - monotonic()))
        except Exception as exc:
            with self.lock:
                self.error = str(exc) or type(exc).__name__
                self.command = None
            self.done.set()

    def close(self):
        self.done.set()
        self.stop()
        if hasattr(self, "thread"):
            self.thread.join(.5)
