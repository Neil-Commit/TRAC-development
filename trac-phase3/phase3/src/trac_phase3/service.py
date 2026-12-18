from __future__ import annotations
from dataclasses import replace
import json
import math
from pathlib import Path
import queue
import socket
import struct
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from .arbiter import Arbiter, Intent, Tracking

if TYPE_CHECKING:
    from trac.pipeline import FrameResult

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "supervisor.json"
FRAME_HEADER = struct.Struct("!4sQdHHI")  # magic, sequence, capture monotonic, width, height, bytes
MAX_FRAME_BYTES = 1280 * 720 * 4


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("phase0_root", "phase1_root"):
        value = Path(config[key])
        config[key] = (ROOT / value).resolve()
    if config["input"] not in ("webots", "webcam"):
        raise ValueError("input must be 'webots' or 'webcam'")
    if not 1 <= int(config["port"]) <= 65535:
        raise ValueError("port must be in 1..65535")
    return config


def tracking_event(result: FrameResult, *, received_at: float, max_pose_age_s: float) -> Tracking:
    """Convert a Phase 0.1 frame result to the supervisor's movement input."""
    target = result.target
    decision = result.decision
    if target is None:
        reason = "pose association unavailable"
    elif target.identity_conflict or target.person_changed:
        reason = "identity conflict: waiting for stable reassociation"
        if target.conflict_progress is not None:
            stable, required = target.conflict_progress
            reason = f"identity conflict {stable}/{required}"
        if target.person_changed:
            reason += " (person changed)"
    elif target.ambiguous or target.status != "TAG_VERIFIED":
        reason = target.reason or "target association unverified"
    elif result.pose_result is None or target.pose_age_s is None:
        reason = "human pose missing"
    elif not (0.0 <= target.pose_age_s <= max_pose_age_s
              and 0.0 <= received_at - result.pose_result.frame_time <= max_pose_age_s):
        reason = "human pose stale or out of sequence"
    elif result.assigned is None or result.pose is None or not result.calibrated:
        reason = result.calibration_note or result.pose_rejection or "assigned tag pose invalid"
    elif decision.is_stop:
        reason = decision.reason
    else:
        return Tracking(received_at, decision.command.linear_mps, decision.command.angular_rps,
                        True, decision.state.value)
    return Tracking(received_at, 0.0, 0.0, False, reason)


class Dashboard:
    def __init__(self, config: dict):
        self.cfg = config
        self.arbiter = Arbiter(float(config["tracking_ttl_s"]))
        self.logs = {name: queue.Queue(maxsize=300) for name in ("Tracking", "Voice", "Webots", "Supervisor")}
        self.central_events: queue.Queue[str] = queue.Queue(maxsize=200)
        self.lock = threading.Lock()
        self.bridge_client: socket.socket | None = None
        self.bridge_connected = threading.Event()
        self.frame_slot: queue.Queue[tuple[int, float, int, int, bytes]] = queue.Queue(maxsize=1)
        self.frame_seq = 0
        self.tracking_alive = False
        self.voice_alive = False
        self.last_voice_heartbeat = 0.0
        self.last_tracking: dict = {}
        self.preview_slot = queue.Queue(maxsize=1)
        self.last_intent = ""
        self.last_supervisor_report = 0.0
        self.decisions: queue.Queue[dict] = queue.Queue(maxsize=8)
        self.status_updates: queue.Queue[str] = queue.Queue(maxsize=1)
        self.window = tk.Tk()
        self.window.title("TRAC Robot Supervisor — Webots Simulation")
        preview_window = tk.Toplevel(self.window)
        preview_window.title("TRAC camera and range")
        preview_window.protocol("WM_DELETE_WINDOW", preview_window.withdraw)
        self.preview = ttk.Label(preview_window, text="Waiting for camera")
        self.preview.pack()
        self.window.geometry("1280x800")
        self.status = tk.StringVar(value="Stopped — virtual wheels at zero")
        ttk.Label(self.window, textvariable=self.status, font=("Segoe UI", 14, "bold")).pack(fill="x", padx=12, pady=8)
        row = ttk.Frame(self.window)
        row.pack(fill="both", expand=True, padx=10, pady=5)
        self.textboxes = {}
        for name in ("Tracking", "Voice", "Webots", "Supervisor"):
            frame = ttk.LabelFrame(row, text=f"{name} process terminal")
            frame.pack(side="left", fill="both", expand=True, padx=4)
            box = tk.Text(frame, width=38, height=30, state="disabled", wrap="word")
            box.pack(fill="both", expand=True)
            self.textboxes[name] = box
        ttk.Label(self.window, text="Central execution log").pack(anchor="w", padx=12)
        self.central = tk.Text(self.window, height=8, state="disabled", wrap="word")
        self.central.pack(fill="x", padx=12, pady=4)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.after(100, self.pump)
        self.threads = [threading.Thread(target=self.accept_bridge, daemon=True),
                        threading.Thread(target=self.tracking_loop, daemon=True),
                        threading.Thread(target=self.voice_loop, daemon=True),
                        threading.Thread(target=self.supervisor_loop, daemon=True)]
        self.stop = threading.Event()
        for thread in self.threads:
            thread.start()
        self.log("Supervisor", f"Input={config['input']}; follow disabled; motors start at zero")

    def log(self, process: str, message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        try:
            self.logs[process].put_nowait(line)
        except queue.Full:
            try:
                self.logs[process].get_nowait()
                self.logs[process].put_nowait(line)
            except queue.Empty:
                pass
        if process == "Supervisor" and ("Voice intent" in message or "action=" in message):
            try: self.central_events.put_nowait(line)
            except queue.Full:
                try: self.central_events.get_nowait(); self.central_events.put_nowait(line)
                except queue.Empty: pass

    def publish_frame(self, seq: int, stamp: float, width: int, height: int, payload: bytes) -> None:
        item = (seq, stamp, width, height, payload)
        try:
            self.frame_slot.put_nowait(item)
        except queue.Full:
            try:
                self.frame_slot.get_nowait()
            except queue.Empty:
                pass
            self.frame_slot.put_nowait(item)

    def accept_bridge(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((self.cfg["host"], int(self.cfg["port"])))
            server.listen(1)
            server.settimeout(0.5)
            self.log("Webots", f"Waiting for Webots bridge at {self.cfg['host']}:{self.cfg['port']}")
            while not self.stop.is_set():
                try:
                    client, address = server.accept()
                except socket.timeout:
                    continue
                client.settimeout(0.5)
                with self.lock:
                    old = self.bridge_client
                    self.bridge_client = client
                if old:
                    try: old.close()
                    except OSError: pass
                self.bridge_connected.set()
                self.log("Webots", f"Bridge connected from {address}; supervisor starts disarmed")
                threading.Thread(target=self.read_bridge, args=(client,), daemon=True).start()
        except Exception as exc:
            self.log("Webots", f"Bridge listener failed: {exc}")
        finally:
            server.close()

    def read_bridge(self, client: socket.socket) -> None:
        try:
            while not self.stop.is_set():
                header = self.recv_exact(client, FRAME_HEADER.size)
                if header is None:
                    break
                magic, seq, stamp, width, height, size = FRAME_HEADER.unpack(header)
                if magic != b"TRCF" or width != self.cfg["camera_width"] or height != self.cfg["camera_height"] or size != width * height * 4 or size > MAX_FRAME_BYTES:
                    raise ValueError("invalid Webots frame header")
                payload = self.recv_exact(client, size)
                if payload is None:
                    break
                if time.monotonic() - stamp <= 0.4:
                    self.publish_frame(seq, stamp, width, height, payload)
                with self.lock:
                    decision = self.arbiter.decision()
                message = json.dumps({"kind":"wheel", "forward_mps":decision.forward_mps,
                                      "turn_rps":decision.turn_rps, "sent_at":time.monotonic()}) + "\n"
                client.sendall(message.encode("utf-8"))
        except Exception as exc:
            self.log("Webots", f"Bridge stream ended: {exc}")
        finally:
            with self.lock:
                if self.bridge_client is client:
                    self.bridge_client = None
                    self.bridge_connected.clear()
                    self.arbiter.worker_restarted()
            try: client.close()
            except OSError: pass

    @staticmethod
    def recv_exact(sock: socket.socket, count: int) -> bytes | None:
        data = bytearray()
        while len(data) < count:
            try:
                block = sock.recv(count - len(data))
            except socket.timeout:
                continue
            if not block:
                return None
            data.extend(block)
        return bytes(data)

    def tracking_loop(self) -> None:
        try:
            sys.path.insert(0, str(self.cfg["phase0_root"] / "src"))
            from trac.config import load_config, with_overrides
            from trac.calibration import load_calibration
            from trac.human_pose import create_backend, ThreadedPoseSource
            from trac.pipeline import TracPipeline
            from trac.camera import WebcamSource
            cfg_file = self.cfg["phase0_root"] / "config" / "trac_config.yaml"
            cfg = with_overrides(load_config(cfg_file), pose_enabled=True,
                                 pose_model=str((self.cfg["phase0_root"] / "models" / "pose_landmarker_lite.task").resolve()))
            if self.cfg["input"] == "webots":
                cfg = replace(cfg, camera=replace(cfg.camera,
                     width=int(self.cfg["camera_width"]), height=int(self.cfg["camera_height"])),
                     calibration=replace(cfg.calibration,
                     file=str((ROOT / "config" / "webots_calibration.json").resolve())))
            cfg.validate()
            calibration = load_calibration(cfg.calibration.path)
            source = ThreadedPoseSource(create_backend(cfg.human_pose), cfg.human_pose)
            pipeline = TracPipeline(cfg, calibration, pose_source=source)
            camera = WebcamSource(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.disable_autofocus) if self.cfg["input"] == "webcam" else None
            self.tracking_alive = True
            self.log("Tracking", "Phase 0.1 pipeline started; following remains gated by supervisor")
            from .geometry import bgra_to_bgr
            while not self.stop.is_set():
                if camera:
                    frame = camera.read()
                    stamp = time.monotonic()
                    if frame is None:
                        result = pipeline.process_no_frame()
                    else:
                        result = pipeline.process(frame, stamp)
                else:
                    try:
                        seq, stamp, w, h, raw = self.frame_slot.get(timeout=0.15)
                        frame = bgra_to_bgr(raw, w, h)
                        self.frame_seq = seq
                        result = pipeline.process(frame, stamp)
                    except queue.Empty:
                        frame = None
                        result = pipeline.process_no_frame()
                decision = result.decision
                tracking = tracking_event(result, received_at=time.monotonic(),
                                          max_pose_age_s=cfg.human_pose.max_pose_age_s)
                data = {"time": tracking.received_at, "valid": tracking.valid,
                        "forward": tracking.forward_mps, "turn": tracking.turn_rps,
                        "reason": tracking.reason,
                        "tag": None if result.assigned is None else result.assigned.tag_id,
                        "distance": None if result.pose is None else result.pose.distance_m,
                        "association": result.target.status.value if result.target else "unavailable"}
                self.last_tracking = data
                with self.lock:
                    self.arbiter.update_tracking(tracking)
                if self.preview_slot.empty():
                    self.preview_slot.put_nowait((frame, result, cfg.navigation))
                self.log("Tracking", f"tag={data['tag']} association={data['association']} dist={data['distance']}m nav={decision.state.value} {data['reason']}")
            pipeline.close()
            if camera: camera.release()
        except Exception as exc:
            self.log("Tracking", f"FATAL: {type(exc).__name__}: {exc}")
            with self.lock:
                self.arbiter.worker_restarted()
        finally:
            self.tracking_alive = False
            with self.lock:
                self.arbiter.worker_health(False)

    def voice_loop(self) -> None:
        capture = None
        try:
            sys.path.insert(0, str(self.cfg["phase1_root"]))
            from src.config_loader import load_all
            from src.audio_input import AudioCapture, list_input_devices, pick_device
            from src.recognizer import VoskBackend
            from src.listening_engine import ListeningEngine, EngineConfig, CommandFinished
            from src.command_processor import CommandProcessor
            config_dir = self.cfg["phase1_root"] / "config"
            app = load_all(config_dir)
            devices = list_input_devices()
            device = pick_device(devices, app.settings.audio.device)
            if device is None:
                raise RuntimeError("No usable microphone found")
            capture = AudioCapture(app.settings.audio.sample_rate, app.settings.audio.block_ms)
            capture.open(device)
            backend = VoskBackend(app.settings.model_path, app.settings, app.commands)
            engine_cfg = replace(EngineConfig.from_settings(app.settings), keep_command_audio=False)
            engine = ListeningEngine(engine_cfg, backend.wake, backend.command,
                                     CommandProcessor(app.commands, app.tool_status).mapper.map)
            self.voice_alive = True
            self.last_voice_heartbeat = time.monotonic()
            self.log("Voice", f"Existing Phase 1.1 Vosk listening engine ready on real microphone: {device.label}")
            while not self.stop.is_set():
                if capture.status.value != "CONNECTED":
                    raise RuntimeError(f"microphone state is {capture.status.value}")
                try: pcm = capture.chunks.get(timeout=0.15)
                except queue.Empty: continue
                self.last_voice_heartbeat = time.monotonic()
                for event in engine.process_audio(pcm):
                    if isinstance(event, CommandFinished) and event.intent is not None:
                        self.log("Voice", f"Intent={event.intent.value}; transcript held in memory only")
                        self.last_intent = event.intent.value
                        try: self.decisions.put_nowait({"intent":event.intent.value})
                        except queue.Full:
                            try: self.decisions.get_nowait(); self.decisions.put_nowait({"intent":event.intent.value})
                            except queue.Empty: pass
        except Exception as exc:
            self.log("Voice", f"FATAL: {type(exc).__name__}: {exc}")
            with self.lock: self.arbiter.worker_restarted()
        finally:
            self.voice_alive = False
            with self.lock: self.arbiter.worker_health(False)
            if capture is not None:
                capture.close()

    def supervisor_loop(self) -> None:
        last_intent = ""
        while not self.stop.wait(0.05):
            now = time.monotonic()
            tracking_time = self.last_tracking.get("time", 0.0)
            tracking_fresh = self.tracking_alive and now - tracking_time <= 0.8
            voice_fresh = self.voice_alive and now - self.last_voice_heartbeat <= 1.5
            healthy = tracking_fresh and voice_fresh and self.bridge_connected.is_set()
            with self.lock:
                self.arbiter.worker_health(healthy)
                try:
                    while True:
                        event = self.decisions.get_nowait()
                        intent = Intent(event["intent"])
                        last_intent = self.arbiter.intent(intent)
                        self.log("Supervisor", f"Voice intent {intent.value}: {last_intent}")
                except queue.Empty:
                    pass
                decision = self.arbiter.decision()
            status = f"Workers: tracking={'OK' if tracking_fresh else 'FAULT/STALE'}  voice={'OK' if voice_fresh else 'FAULT/STALE'}  Webots={'CONNECTED' if self.bridge_connected.is_set() else 'WAITING'} | {decision.reason} | v={decision.forward_mps:.2f} m/s ω={decision.turn_rps:.2f} rad/s"
            try: self.status_updates.put_nowait(status)
            except queue.Full:
                try: self.status_updates.get_nowait(); self.status_updates.put_nowait(status)
                except queue.Empty: pass
            if time.monotonic() - self.last_supervisor_report >= 1.0:
                self.last_supervisor_report = time.monotonic()
                self.log("Supervisor", f"intent={last_intent or 'none'} action={decision.reason}; virtual v={decision.forward_mps:.2f}, ω={decision.turn_rps:.2f}")

    def pump(self) -> None:
        try:
            frame, result, nav = self.preview_slot.get_nowait()
        except queue.Empty:
            pass
        else:
            if frame is None:
                self.preview.configure(image="", text="Waiting for camera")
            else:
                import cv2
                img = cv2.resize(frame, (640, 360))
                origin = (99, 338)
                scale = 75 / nav.desired_distance_m
                cal = result.calibration
                cv2.rectangle(img, (0, 171), (210, 359), (25, 25, 25), -1)
                def point(distance, bearing):
                    return (origin[0] + round(scale * distance * math.sin(bearing)),
                            origin[1] - round(scale * distance * math.cos(bearing)))
                if cal is not None:
                    left = math.atan2(-cal.cx, cal.fx)
                    right = math.atan2(frame.shape[1] - cal.cx, cal.fx)
                    for angle in (left, right):
                        cv2.line(img, origin, point(1.9 * nav.desired_distance_m, angle), (220, 220, 220), 1)
                    for distance, color in ((nav.desired_distance_m, (0, 220, 255)),
                                            (nav.min_safe_distance_m, (60, 60, 255))):
                        radius = round(scale * distance)
                        cv2.ellipse(img, origin, (radius, radius), 0, -90 + math.degrees(left),
                                    -90 + math.degrees(right), color, 2)
                    if result.pose is not None:
                        p = point(result.pose.distance_m, math.radians(result.pose.angle_deg))
                        if 0 <= p[0] <= 210 and 171 <= p[1] <= 338:
                            cv2.circle(img, p, 4, (80, 255, 80), -1)
                for i, label in enumerate((f"Follow {nav.desired_distance_m:.2f} m",
                                           f"Minimum {nav.min_safe_distance_m:.2f} m",
                                           f"Tag {result.pose.distance_m:.2f} m" if result.pose else "Tag range unavailable")):
                    cv2.putText(img, label, (5, 187 + 17*i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                ((0, 220, 255), (60, 60, 255), (80, 255, 80))[i], 1, cv2.LINE_AA)
                photo = tk.PhotoImage(data=cv2.imencode(".ppm", img)[1].tobytes(), format="PPM")
                self.preview.configure(image=photo, text="")
                self.preview.image = photo
        if not self.window.winfo_exists(): return
        try:
            while True: self.status.set(self.status_updates.get_nowait())
        except queue.Empty:
            pass
        for name, box in self.textboxes.items():
            while True:
                try: line = self.logs[name].get_nowait()
                except queue.Empty: break
                box.configure(state="normal"); box.insert("end", line + "\n"); box.see("end"); box.configure(state="disabled")
        while True:
            try: line = self.central_events.get_nowait()
            except queue.Empty: break
            self.central.configure(state="normal"); self.central.insert("end", line + "\n")
            self.central.see("end"); self.central.configure(state="disabled")
        while True:
            try: line = self.logs["Supervisor"].get_nowait()
            except queue.Empty: break
            self.textboxes["Supervisor"].configure(state="normal"); self.textboxes["Supervisor"].insert("end", line + "\n"); self.textboxes["Supervisor"].see("end"); self.textboxes["Supervisor"].configure(state="disabled")
            self.central.configure(state="normal"); self.central.insert("end", line + "\n"); self.central.see("end"); self.central.configure(state="disabled")
        self.window.after(100, self.pump)

    def close(self) -> None:
        self.stop.set()
        with self.lock: self.arbiter.worker_restarted()
        with self.lock:
            client = self.bridge_client
            self.bridge_client = None
        if client:
            try: client.close()
            except OSError: pass
        self.window.destroy()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="TRAC Phase 3 local simulation supervisor")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", choices=("webots", "webcam"))
    args = parser.parse_args()
    config = load_config(args.config)
    if args.input:
        config["input"] = args.input
    Dashboard(config).window.mainloop()


if __name__ == "__main__":
    main()
