import socket
from math import isclose
from queue import Full, Empty
from threading import Lock, Event, Thread
from time import monotonic
from .simulated import Simulated
from ..contracts import State, WorkerHealth, number
from ..wire import FRAME, REPLY, receive


class Webots(Simulated):
    """Exchange the latest image and one supervisor command per frame."""

    def __init__(self, cfg, frames):
        super().__init__(cfg, frames)
        self.cfg, self.frames = cfg, frames
        self.lock, self.done = Lock(), Event()
        self.epoch, self.last, self.error = 0, 0., "Waiting for Webots"
        self.observed_epoch = -1

    def connect(self):
        self.server = socket.socket()
        self.server.bind((self.cfg["host"], self.cfg["port"]))
        self.server.listen(1)
        self.server.settimeout(.2)
        self.thread = Thread(target=self._serve, daemon=True, name="webots")
        self.thread.start()

    def health(self):
        with self.lock:
            online = self.connected and monotonic() - self.last < .5
            self.observed_epoch = self.epoch if online else -1
            return WorkerHealth(State.HEALTHY if online else State.STALE, self.last,
                                "" if online else self.error or "Camera stream timed out", self.epoch)

    def apply(self, command):
        with self.lock:
            # A reconnect between the health check and this command invalidates the decision.
            if self.epoch != self.observed_epoch:
                self.stop()
                return
            super().apply(command)

    def _serve(self):
        while not self.done.is_set():
            try:
                client, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                with client:
                    self._stream(client)
            except Exception as exc:
                self.error = str(exc)[:300]
            finally:
                with self.lock:
                    self.connected = False
                    self.stop()
                    self.epoch += 1

    def _stream(self, client):
        previous = 0
        while not self.done.is_set():
            deadline = monotonic() + .5
            header = receive(client, FRAME.size, deadline)
            magic, seq, stamp, w, h, fov, size = FRAME.unpack(header)
            if (magic != b"CAM1" or seq <= previous or not number(stamp)
                    or (w, h) != (self.cfg["camera_width"], self.cfg["camera_height"])
                    or not isclose(fov, self.cfg["camera_fov_rad"], abs_tol=1e-5) or size != w*h*4):
                raise ValueError("Camera sequence, dimensions or field of view mismatch")
            previous = seq
            raw = receive(client, size, deadline)
            now = monotonic()
            if not 0 <= now - stamp < min(.3, self.cfg["tracking_ttl_s"]):
                raise ValueError("Camera frame expired")
            if self.cfg["input"] == "webots":
                try:
                    self.frames.put_nowait((stamp, w, h, raw))
                except Full:
                    try:
                        self.frames.get_nowait()
                    except Empty:
                        pass
                    self.frames.put_nowait((stamp, w, h, raw))
            with self.lock:
                self.last, self.connected, self.error = now, True, ""
                cmd = self.command
                if cmd.expires <= now:
                    reply = REPLY.pack(b"CMD1", seq, 0, now + .25, 0., 0.)
                else:
                    reply = REPLY.pack(b"CMD1", seq, cmd.decision_id, cmd.expires,
                                       cmd.forward_mps, cmd.turn_rps)
            client.sendall(reply)

    def close(self):
        self.done.set()
        self.server.close()
        self.thread.join(1)
        super().close()
