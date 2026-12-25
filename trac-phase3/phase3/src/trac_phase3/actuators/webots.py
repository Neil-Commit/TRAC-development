import socket
from dataclasses import replace
from math import isclose
from queue import Full, Empty
from threading import Lock, Event, Thread
from time import monotonic
from .simulated import Simulated
from ..contracts import State, WorkerHealth, number
from ..wire import (FRAME, FRAME_POSE, TELEMETRY_LAYOUTS, CAMERA_ACK, CHANNEL,
                    receive, unpack_frame, unpack_capture_pose, pack_reply, unpack_telemetry)


class Webots(Simulated):
    """Keep control telemetry independent of latest-only camera delivery."""

    def __init__(self, cfg, frames):
        super().__init__(cfg, frames)
        self.cfg, self.frames = cfg, frames
        self.lock, self.done = Lock(), Event()
        self.epoch, self.last, self.error = 0, 0., "Waiting for Webots"
        self.observed_epoch = -1
        self.latest = None
        self.control_client = self.camera_client = None
        self.control_session = 0
        self.camera_error = ""
        self.last_camera = 0.

    def connect(self):
        self.server = socket.socket()
        self.server.bind((self.cfg["host"], self.cfg["port"]))
        self.server.listen(1)
        self.server.settimeout(.2)
        self.camera_server = socket.socket()
        camera_port = self.cfg["port"]+1 if self.cfg["port"] else 0
        self.camera_server.bind((self.cfg["host"],camera_port))
        self.camera_server.listen(1)
        self.camera_server.settimeout(.2)
        self.camera_thread = Thread(target=self._camera_serve,daemon=True,name="webots-camera")
        self.camera_thread.start()
        self.thread = Thread(target=self._serve, daemon=True, name="webots")
        self.thread.start()

    def health(self):
        with self.lock:
            online = self.connected and monotonic() - self.last < .5
            self.observed_epoch = self.epoch if online else -1
            return WorkerHealth(State.HEALTHY if online else State.STALE, self.last,
                                "" if online else self.error or "Actuator telemetry timed out", self.epoch)

    def feedback(self):
        with self.lock:
            return self.latest if self.connected and self.observed_epoch == self.epoch else None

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
                self.control_client = client
                with client:
                    self._stream(client)
            except Exception as exc:
                self.error = str(exc)[:300]
            finally:
                with self.lock:
                    self.control_client = None
                    self.control_session = 0
                    self.connected = False
                    self.stop()
                    self.epoch += 1

    def _camera_serve(self):
        while not self.done.is_set():
            try:
                client,_ = self.camera_server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                self.camera_client = client
                with client:
                    magic,session = CHANNEL.unpack(receive(client,CHANNEL.size,monotonic()+1.))
                    if magic!=b"IMG1" or not session or session!=self.control_session:
                        raise ValueError("Camera belongs to a different controller session")
                    previous = 0
                    while not self.done.is_set():
                        if session!=self.control_session:
                            raise ConnectionError("Control session changed")
                        deadline = monotonic()+1.
                        header = receive(client,FRAME.size,deadline)
                        seq,stamp,w,h,fov,size,_ = unpack_frame(header)
                        if (seq <= previous or (w,h)!=(self.cfg["camera_width"],self.cfg["camera_height"])
                                or not isclose(fov,self.cfg["camera_fov_rad"],abs_tol=1e-5)
                                or not 0 < size <= w*h*4):
                            raise ValueError("Invalid camera frame")
                        previous = seq
                        pose = (unpack_capture_pose(receive(client, FRAME_POSE.size, deadline))
                                if header[:4] == b"CAM4" else None)
                        raw = receive(client,size,deadline)
                        if session!=self.control_session:
                            raise ConnectionError("Control session changed")
                        if 0 <= monotonic()-stamp < min(.3,self.cfg["tracking_ttl_s"]):
                            if self.cfg["input"]=="webots":
                                frame = (stamp, w, h, raw)
                                if pose is not None:
                                    frame += (pose, session)
                                try:
                                    self.frames.put_nowait(frame)
                                except Full:
                                    try: self.frames.get_nowait()
                                    except Empty: pass
                                    self.frames.put_nowait(frame)
                            self.last_camera,self.camera_error = stamp,""
                        else:
                            self.camera_error = "Discarded expired camera frame"
                        client.sendall(CAMERA_ACK.pack(b"ACK1",seq))
            except Exception as exc:
                self.camera_error = str(exc)[:300]
            finally:
                self.camera_client = None

    def _control_stream(self,client,prefix):
        previous = 0
        capability = None
        session = 0
        while not self.done.is_set():
            layout = TELEMETRY_LAYOUTS.get(prefix)
            if layout is None:
                raise ValueError("Invalid actuator telemetry header")
            packet = prefix+receive(client,layout.size-4,monotonic()+1.5)
            seq,fb = unpack_telemetry(packet)
            if not session:
                session = seq>>32
                self.control_session = session
            if not session or seq>>32!=session or seq<=previous or fb.timestamp>monotonic():
                raise ValueError("Invalid telemetry session, sequence or timestamp")
            if capability is not None and capability != fb.supported:
                raise ValueError("Actuator capability changed")
            previous,capability = seq,fb.supported
            now = monotonic()
            with self.lock:
                self.last,self.connected = fb.timestamp,True
                self.latest = replace(fb, bridge_session=session)
                self.error = ""
                reply = pack_reply(seq,self.command,now)
            client.sendall(reply)
            prefix = receive(client,4,monotonic()+1.5)

    def _stream(self, client):
        prefix = receive(client,4,monotonic()+.5)
        if prefix in TELEMETRY_LAYOUTS:
            return self._control_stream(client,prefix)
        if self.cfg["profile"]=="webots":
            raise ValueError("Old controller protocol. Reload the current Webots world.")
        return self._legacy_stream(client,prefix)

    def _legacy_stream(self, client,prefix):
        previous = 0
        capability = None
        while not self.done.is_set():
            deadline = monotonic() + .5
            header = prefix+receive(client, FRAME.size-4, deadline)
            prefix = b""
            if header[:4] == b"CAM4":
                raise ValueError("Camera pose records require the separate camera channel")
            seq, stamp, w, h, fov, size, feedback = unpack_frame(header)
            if capability is not None and capability != feedback.supported:
                raise ValueError("Drawer capability changed mid-stream")
            capability = feedback.supported
            if (seq <= previous or not number(stamp)
                    or (w, h) != (self.cfg["camera_width"], self.cfg["camera_height"])
                    or not isclose(fov, self.cfg["camera_fov_rad"], abs_tol=1e-5) or (header[:4] == b"CAM2" and size != w*h*4)
                    or not 0 < size <= w*h*4):
                raise ValueError("Camera sequence, dimensions or field of view mismatch")
            previous = seq
            raw = receive(client, size, deadline)
            now = monotonic()
            if not 0 <= now - stamp < min(.3, self.cfg["tracking_ttl_s"]):
                with self.lock:
                    self.stop()
                    # Preserve only the last good feedback and its ORIGINAL timestamp.
                    self.error = "Discarded expired camera frame"
                client.sendall(pack_reply(seq, self.command, now))
                prefix = receive(client,4,monotonic()+.5)
                continue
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
                self.latest = feedback
                reply = pack_reply(seq, self.command, now)
            client.sendall(reply)
            prefix = receive(client,4,monotonic()+.5)

    def close(self):
        self.done.set()
        for client in (self.control_client,self.camera_client):
            if client is not None:
                try: client.shutdown(socket.SHUT_RDWR)
                except OSError: pass
        self.server.close()
        self.camera_server.close()
        self.thread.join(1)
        self.camera_thread.join(1)
        super().close()
