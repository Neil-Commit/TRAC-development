"""Control telemetry remains live while the separate camera socket is delayed."""
import os
import socket
from secrets import randbits
from queue import Empty
from threading import Thread
from time import monotonic
from trac_phase3.contracts import DrawerFeedback, HOLD
from trac_phase3.motion_trace import motion_trace
from trac_phase3.wire import (FRAME,REPLY,CAMERA_ACK,CHANNEL,ZERO,receive,pack_frame,
                              pack_telemetry,decode_reply)


class ControlLink:
    def __init__(self,address,travel=.27):
        from queue import Queue
        from threading import Event
        self.address,self.travel = address,travel
        self.camera_address = address[0],address[1]+1
        self.frames,self.done = Queue(1),Event()
        self.output = (0.,ZERO,HOLD)
        self.feedback = None
        self.session = 0
        self.connected = False

    def command(self,now):
        expiry,rates,drawer = self.output
        return (rates,drawer) if now < expiry else (ZERO,HOLD)

    def speeds(self,now):
        return self.command(now)[0]

    def send(self,frame):
        from queue import Full
        try: self.frames.put_nowait(frame)
        except Full:
            try: self.frames.get_nowait()
            except Empty: pass
            self.frames.put_nowait(frame)

    def camera_run(self):
        address = self.camera_address
        while not self.done.is_set():
            if not self.connected:
                self.done.wait(.01)
                continue
            try:
                with socket.create_connection(address,timeout=.5) as conn:
                    session = self.session
                    conn.sendall(CHANNEL.pack(b"IMG1",session))
                    while not self.done.is_set():
                        if session!=self.session:
                            raise ConnectionError("Control session changed")
                        try: frame = self.frames.get(timeout=.1)
                        except Empty: continue
                        seq,stamp,w,h,fov,image,fb,*extra = frame
                        if not 0 <= monotonic()-stamp < .25: continue
                        if fb.position_xy is not None and fb.bridge_session != session:
                            continue
                        magic = b"CAM2"
                        if extra and extra[0] in ("png", "bgra"):
                            magic = b"CAM4" if fb.position_xy is not None else b"CAM3"
                        conn.settimeout(.5)
                        if seq % 30 == 0:
                            motion_trace("camera send", frame=seq, captured=stamp, bytes=len(image),
                                         queue_ms=(monotonic()-stamp)*1000)
                        conn.sendall(pack_frame(seq,stamp,w,h,fov,len(image),fb,magic))
                        conn.sendall(image)
                        ack = receive(conn,CAMERA_ACK.size,monotonic()+.75)
                        if CAMERA_ACK.unpack(ack)!=(b"ACK1",seq):
                            raise ValueError("Camera acknowledgement mismatch")
            except Exception as exc:
                print("Webots camera waiting",exc,flush=True)
                self.done.wait(.2)

    def run(self):
        camera_started = False
        period = .025 if os.environ.get("TRAC_PI_ODOMETRY_TRIAL") == "1" else .05
        while not self.done.is_set():
            try:
                self.session = randbits(32) or 1
                with socket.create_connection(self.address,timeout=.25) as conn:
                    seq = last_decision = last_action = 0
                    last_drawer = HOLD
                    last_motion = None
                    while not self.done.is_set():
                        started = monotonic()
                        fb = self.feedback
                        if fb is None:
                            self.done.wait(.01)
                            continue
                        seq += 1
                        conn.settimeout(.20)
                        wire_seq = self.session<<32 | seq
                        conn.sendall(pack_telemetry(wire_seq,fb))
                        packet = receive(conn,REPLY.size,started+1.5)
                        expiry,rates,drawer,decision = decode_reply(packet,wire_seq,monotonic(),
                                                                    self.travel,allow_expired=True)
                        if decision and decision < last_decision:
                            raise ValueError("Old supervisor decision")
                        if drawer != HOLD:
                            if (not fb.supported or drawer.action_id < last_action or
                                    drawer.action_id==last_action and drawer!=last_drawer):
                                raise ValueError("Old drawer action")
                            last_action,last_drawer = drawer.action_id,drawer
                        last_decision = max(decision,last_decision)
                        moving = rates != ZERO
                        if moving != last_motion:
                            _, _, _, _, v, w, *_ = REPLY.unpack(packet)
                            motion_trace("bridge receipt", decision=decision, v=v, w=w, expires=expiry,
                                         left=rates[0], right=rates[1])
                            last_motion = moving
                        self.output = expiry,rates,drawer
                        self.connected = True
                        if not camera_started:
                            Thread(target=self.camera_run,daemon=True,name="camera-link").start()
                            camera_started = True
                        self.done.wait(max(0.,started+period-monotonic()))
            except Exception as exc:
                self.output = (0.,ZERO,HOLD)
                self.connected = False
                print("Webots control stopped",exc,flush=True)
                self.done.wait(.2)
