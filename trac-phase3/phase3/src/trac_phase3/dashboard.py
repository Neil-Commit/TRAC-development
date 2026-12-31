"""Stable operator display with a separate optional diagnostic window."""
from collections import deque
from pprint import pformat
from queue import Empty
from time import monotonic, strftime

from .contracts import Intent, State

VOICE_LABELS = {intent.value: intent.name.replace("_", " ") for intent in Intent}


class Dashboard:
    def __init__(self, runtime):
        import tkinter as tk
        from tkinter import ttk

        self.runtime = runtime
        self.window = root = tk.Tk()
        root.withdraw()
        root.title("TRAC Supervisor")
        wrap = round(470 * root.winfo_fpixels("1i") / 96)
        root.configure(bg="white")
        self.diagnostic = None
        self.diagnostics_enabled = tk.BooleanVar(root, False)
        self.recent_logs = deque(maxlen=240)
        self.last_values = {}
        self.last_target = self.last_command = None
        self.last_diagnostics = 0.
        self.preview_control = getattr(runtime.workers["tracking"], "preview_enabled", None)
        if self.preview_control is not None:
            self.preview_control.clear()

        controls = tk.Frame(root, bg="white")
        controls.pack(fill="x", padx=16, pady=(12, 8))
        tk.Checkbutton(controls, text="Diagnostic Mode", variable=self.diagnostics_enabled,
                       command=self.toggle_diagnostics, bg="white", activebackground="white").pack(side="left")
        ttk.Button(controls, text="EMERGENCY STOP",
                   command=lambda: runtime.request("emergency")).pack(side="right")
        ttk.Button(controls, text="Reset stop", command=lambda: runtime.request("reset")).pack(side="right", padx=8)

        status = tk.Frame(root, bg="white")
        status.pack(fill="x", padx=16, pady=(0, 8))
        status.columnconfigure(1, weight=1)
        self.fields = {}
        status_rows = [
            ("state", "System state"), ("voice", "Voice command"), ("target", "Target"),
            ("movement", "Permitted movement"), ("reason", "Decision reason"), ("bridge", "Webots bridge"),
        ]
        if runtime.cfg.get("tag_recovery"):
            status_rows.append(("lop", "Last observed position"))
        for row, (name, label) in enumerate(status_rows):
            tk.Label(status, text=label, width=20, anchor="nw", bg="white").grid(row=row, column=0, sticky="nw")
            field = tk.Label(status, text="", height=2 if name == "reason" else 1, width=55,
                             wraplength=wrap if name == "reason" else 0,
                             anchor="nw", justify="left", bg="white")
            field.grid(row=row, column=1, sticky="ew")
            self.fields[name] = field

        tk.Label(root, text="Command preview", anchor="w", bg="white").pack(fill="x", padx=16)
        console_frame = tk.Frame(root, bg="white")
        console_frame.pack(fill="x", padx=16, pady=(3, 12))
        self.console = self.make_log(console_frame, height=9)
        root.update_idletasks()
        width, height = max(690, root.winfo_reqwidth()), max(415, root.winfo_reqheight())
        root.minsize(width, height)
        root.geometry(f"{width}x{height}")
        root.deiconify()
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        self.timer = root.after(50, self.pump)
        root.bind("<Destroy>", self.cancel_timer, add="+")

    def cancel_timer(self, event):
        if event.widget is self.window and self.timer:
            self.window.after_cancel(self.timer)
            self.timer = None

    @staticmethod
    def make_log(parent, height):
        import tkinter as tk
        from tkinter import ttk

        scrollbar = ttk.Scrollbar(parent)
        scrollbar.pack(side="right", fill="y")
        box = tk.Text(parent, bg="black", fg="white", state="disabled", font=("Consolas", 10),
                      wrap="none", padx=8, pady=5, height=height, width=65, borderwidth=0,
                      yscrollcommand=scrollbar.set)
        box.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=box.yview)
        return box

    @staticmethod
    def append(box, lines, limit=120):
        if not lines:
            return
        follow_tail = box.yview()[1] >= .999
        box.configure(state="normal")
        box.insert("end", "\n".join(lines) + "\n")
        excess = int(box.index("end-1c").split(".")[0]) - 1 - limit
        if excess > 0:
            box.delete("1.0", f"{excess + 1}.0")
        if follow_tail:
            box.see("end")
        box.configure(state="disabled")

    def set_fields(self, values):
        for name, value in zip(self.fields, values):
            if self.last_values.get(name) != value:
                self.fields[name].configure(text=value)
                self.last_values[name] = value

    def operator_status(self, snapshot, now):
        if snapshot is None:
            fault = self.runtime.faults.get("supervisor")
            return ("Faulted" if fault else "Stopped", self.last_values.get("voice", "—"),
                    "Tag lost", "Stopped", fault or "Waiting for supervisor",
                    "Disconnected" if self.runtime.cfg["actuator"] == "webots" else "Not in use"), None
        decision, health, samples, intent, response, _, emergency, _ = snapshot
        failed = any(item.state == State.FAULT for item in health.values())
        tracking = samples.get("tracking")
        p = tracking.payload if tracking else None
        fresh = (tracking is not None and 0 <= now - tracking.timestamp_monotonic < self.runtime.cfg["tracking_ttl_s"]
                 and health["tracking"].state == State.HEALTHY)
        if not fresh or not p.tag_visible:
            target = "Tag lost"
        elif p.person_verified and now < p.pose_expires and not p.ambiguous:
            target = "Tag and pose valid"
        else:
            target = "Pose uncertain"
        search = decision.recovery in ("search", "search_return") or (
            p is not None and p.tracking_state == "TAG_LOST_POSE_REACQUIRE" and decision.motion_authorized)
        progress = decision.recovery_progress
        if progress and progress.outcome == "cancelled":
            target = "Search cancelled"
        elif decision.recovery == "search_paused":
            target = "Recovery paused"
        elif decision.recovery == "search_hold" and target == "Tag lost":
            target = "Search complete" if progress and progress.outcome == "complete" else "Search stopped"
        acquiring = search or (p is not None and p.reason.startswith("Acquiring tag-plus-pose"))
        if decision.motion_authorized:
            movement = ("Return heading" if decision.recovery == "search_return" else
                        "Reacquiring" if search else "Forward" if decision.forward_mps > 0
                        else "Turn Left" if decision.turn_rps > 0 else "Turn Right")
        else:
            movement = "Stopped"
        if failed:
            state = "Faulted"
        elif emergency:
            state = "Stopped"
        elif decision.motion_authorized:
            state = "Reacquiring" if search or decision.recovery == "centering" else "Following"
        elif response == "FOLLOW waiting for valid tracking":
            state = "Reacquiring"
        elif "stop" in decision.blocking_sources:
            state = "Stopped"
        else:
            state = "Reacquiring" if acquiring else "Holding"

        reason = decision.reason.replace("\n", " ")
        if progress and progress.outcome == "cancelled" and not decision.blocking_sources:
            reason = "Search cancelled · " + progress.cause.replace("_", " ").lower()
        if decision.recovery == "search_wait" and decision.scan_not_before is not None:
            reason = f"Tag lost · scan in {max(0., decision.scan_not_before - now):.1f} s"
        if progress and progress.target_deg is not None and search:
            reason += f" · heading target {progress.target_deg:+.1f}° · {progress.travel_deg:.1f}° swept"
        if response == "FOLLOW waiting for valid tracking" or response.startswith("FOLLOW expired"):
            reason = response
        if len(reason) > 118:
            reason = reason[:115].rstrip() + "…"
        bridge = "Not in use"
        if self.runtime.cfg["actuator"] == "webots":
            if health["actuator"].state == State.HEALTHY:
                bridge = "Connected"
            elif self.runtime.output.connected:
                bridge = "Connected · feedback stale"
            else:
                bridge = "Disconnected"
        return (state, VOICE_LABELS.get(intent, intent or "—"), target, movement, reason, bridge), decision

    def pump(self):
        snapshot, entries = self.runtime.read()
        self.recent_logs.extend(f"{source}: {line}" for source, line in entries)
        now = monotonic()
        fields, decision = self.operator_status(snapshot, now)
        self.set_fields(fields)
        if "lop" in self.fields:
            lop = decision.last_observed_position if decision else None
            value = f"Tag {lop.tag_id} · {lop.label()}" if lop else "No saved point"
            if self.last_values.get("lop") != value:
                self.fields["lop"].configure(text=value)
                self.last_values["lop"] = value
        _, _, target, movement, _, _ = fields
        lines = [f"[{line[:8]}] Voice: {VOICE_LABELS[line[10:]]}"
                 for source, line in entries if source == "voice" and line[10:] in VOICE_LABELS]
        lines.extend(f"[{line[:8]}] {line[10:]}" for source, line in entries if source == "recovery")
        stamp = strftime("%H:%M:%S")
        if target != self.last_target:
            suffix = " — STOP" if target != "Tag and pose valid" and movement == "Stopped" else ""
            lines.append(f"[{stamp}] {target}{suffix}")
            self.last_target = target
        if movement != self.last_command:
            detail = ""
            if decision and movement == "Forward":
                detail = f" {decision.forward_mps:.2f} m/s"
            elif decision and movement != "Stopped":
                detail = f" {decision.turn_rps:+.2f} rad/s"
            lines.append(f"[{stamp}] Command: {movement.upper()}{detail}")
            self.last_command = movement
        self.append(self.console, lines)
        if self.diagnostic is not None:
            self.append(self.worker_log, [f"{source}: {line}" for source, line in entries], limit=240)
            if now - self.last_diagnostics >= .5:
                self.update_diagnostics(snapshot, now)
                self.last_diagnostics = now
        self.timer = self.window.after(100, self.pump)

    def toggle_diagnostics(self):
        if self.diagnostics_enabled.get():
            self.open_diagnostics()
        else:
            self.close_diagnostics()

    def open_diagnostics(self):
        import tkinter as tk
        from tkinter import ttk

        if self.diagnostic is not None:
            return
        self.diagnostics_enabled.set(True)
        self.diagnostic = dialog = tk.Toplevel(self.window)
        dialog.title("TRAC Diagnostic Mode")
        dialog.geometry("880x600")
        dialog.protocol("WM_DELETE_WINDOW", self.close_diagnostics)
        audio = ttk.Frame(dialog, padding=8)
        audio.pack(fill="x")
        ttk.Label(audio, text="Microphone").pack(side="left")
        self.microphone = ttk.Combobox(audio, state="readonly", width=42)
        self.microphone.pack(side="left", padx=6)
        ttk.Button(audio, text="Refresh", command=self.refresh_microphones).pack(side="left")
        ttk.Button(audio, text="Apply", command=self.apply_microphone).pack(side="left", padx=6)
        self.audio_status = ttk.Label(dialog, padding=(8, 0))
        self.audio_status.pack(fill="x")
        self.refresh_microphones()
        workers = ttk.Frame(dialog, padding=8)
        workers.pack(fill="x")
        for name in self.runtime.workers:
            ttk.Button(workers, text=f"Restart {name}", command=lambda n=name: self.runtime.request(n)).pack(side="left")
        tabs = ttk.Notebook(dialog)
        tabs.pack(fill="both", expand=True, padx=8, pady=8)
        for title, name in (("Worker logs", "worker_log"), ("Telemetry and payloads", "payloads"),
                            ("Camera and pose", "camera_panel")):
            tab = ttk.Frame(tabs)
            tabs.add(tab, text=title)
            if name == "camera_panel":
                cfg = self.runtime.cfg
                if cfg.get("camera_profile"):
                    from math import atan, degrees, tan
                    w, h = cfg["camera_width"], cfg["camera_height"]
                    fov = cfg["camera_fov_rad"]
                    vfov = 2 * atan(h / w * tan(fov / 2))
                    ttk.Label(tab, text=f'Webots  {cfg["camera_profile"]}    {w} x {h}    '
                              f'{degrees(fov):.1f}° H / {degrees(vfov):.1f}° V    '
                              f'{cfg["camera_fps"]} FPS target    Preview 640 x 360').pack()
                self.preview = ttk.Label(tab, text="Waiting for diagnostic preview")
                self.preview.pack()
                self.landmarks = self.make_log(tab, height=6)
            else:
                setattr(self, name, self.make_log(tab, height=24))
        self.person_image = None
        if "person_detector_model" in self.runtime.cfg:
            tab = ttk.Frame(tabs)
            tabs.add(tab, text="Person detector")
            self.person_status = ttk.Label(tab, padding=8, wraplength=780)
            self.person_status.pack(fill="x")
            self.person_image = ttk.Label(tab)
            self.person_image.pack()
        self.append(self.worker_log, list(self.recent_logs), limit=240)
        if self.preview_control is not None:
            try:
                self.runtime.preview.get_nowait()
            except Empty:
                pass
            self.preview_control.set()
        else:
            self.preview.configure(text="Camera preview unavailable for this profile")

    def close_diagnostics(self):
        if self.preview_control is not None:
            self.preview_control.clear()
        if self.diagnostic is not None:
            self.diagnostic.destroy()
            self.diagnostic = None
        self.diagnostics_enabled.set(False)

    def refresh_microphones(self):
        try:
            from .audio_devices import devices
            self.audio_devices = devices(self.runtime.cfg)
            self.microphone["values"] = [f"{d.index}  {d.label}" for d in self.audio_devices]
            selected = self.runtime.cfg.get("microphone")
            index = next((i for i, d in enumerate(self.audio_devices)
                          if d.index == selected or (isinstance(selected, str)
                          and selected.casefold() in d.name.casefold())), None)
            if index is None:
                index = next((i for i, d in enumerate(self.audio_devices) if d.is_default), 0)
            if self.audio_devices:
                self.microphone.current(index)
            else:
                self.microphone.set("")
            self.audio_status.configure(text="" if self.audio_devices else "No microphones found")
        except Exception as exc:
            self.audio_devices = []
            self.microphone.set("")
            self.audio_status.configure(text=str(exc)[:100])

    def apply_microphone(self):
        i = self.microphone.current()
        if not 0 <= i < len(self.audio_devices):
            self.audio_status.configure(text="Choose a microphone")
            return
        self.runtime.request(("microphone", self.audio_devices[i].index))
        self.audio_status.configure(text="Restarting voice. New FOLLOW required.")

    @staticmethod
    def replace_text(box, content):
        x, y = box.xview()[0], box.yview()[0]
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", content)
        box.xview_moveto(x)
        box.yview_moveto(y)
        box.configure(state="disabled")

    def update_diagnostics(self, snapshot, now):
        import tkinter as tk

        if snapshot is not None:
            decision, health, samples, intent, response, rates, emergency, drops = snapshot
            data = dict(decision=decision, workers=health,
                        timing=getattr(self.runtime, "timing", None),
                        event_age_s={name: round(now - event.timestamp_monotonic, 3)
                                     for name, event in samples.items()},
                        events=samples, intent=intent, response=response, wheel_targets=rates,
                        feedback=self.runtime.feedback, emergency=emergency, queue_replacements=drops,
                        camera_error=getattr(self.runtime.output, "camera_error", ""))
            if self.runtime.cfg.get("profile") == "webots":
                data.update(cabinet=self.runtime.cfg["cabinet_geometry"], wheels=self.runtime.cfg["wheel_geometry"])
            self.replace_text(self.payloads, pformat(data, width=105, sort_dicts=False))
        if self.runtime.preview is not None:
            try:
                frame, result, navigation = self.runtime.preview.get_nowait()
                from .workers.preview import render
                self.preview.image = tk.PhotoImage(data=render(frame, result, navigation), format="PPM")
                self.preview.configure(image=self.preview.image, text="")
                pose = result.pose_result
                raw = {"association": result.target.pose_detail if result.target else "",
                       "scores_in_torso_lengths": result.target.association_scores if result.target else (),
                       "pose_input_px": pose.input_side_px if pose else None,
                       "pose_padding": pose.padding if pose else None,
                       "empty_results": pose.empty_count if pose else None,
                       "raw_people": len(pose.poses) if pose else 0,
                       "qualified_people": result.target.num_people if result.target else 0,
                       "torso_confidence": [round(p.confidence, 3) for p in pose.poses] if pose else [],
                       "pose_captured": pose.frame_time if pose else None,
                       "pose_completed": pose.completed_at if pose else None,
                       "tag_corners_px": result.assigned.corners.tolist() if result.assigned else (),
                       "pose_frame": pose.frame_id if pose else None,
                       "pose_landmarks_px": [dict(person.landmarks) for person in pose.poses] if pose else []}
                self.replace_text(self.landmarks, pformat(raw, width=95))
            except Empty:
                pass
        if self.person_image is not None:
            self.update_person_diagnostics(now)

    def update_person_diagnostics(self, now):
        import tkinter as tk
        from .vision.person_diagnostics import MAX_AGE_S, STABLE_FRAMES, render

        worker = getattr(self.runtime.workers["tracking"], "person_diagnostics", None)
        result, error = worker.latest if worker is not None else (None, "")
        if result is None or not 0 <= now - result.captured < MAX_AGE_S:
            detail = ("Detector error: " + error if error else
                      "Detector result expired" if result is not None else "Waiting for a fresh detector frame")
            self.person_status.configure(text=f"Diagnostic only • {detail}")
            self.person_image.configure(image="")
            self.person_image.image = None
            return
        self.person_image.image = tk.PhotoImage(data=render(result), format="PPM")
        self.person_image.configure(image=self.person_image.image)
        self.person_status.configure(
            text=f"Diagnostic only • {result.candidate_status} ({result.progress}/{STABLE_FRAMES})\n"
                 f"Pose baseline: {result.baseline_status} • {len(result.regions)} person regions • "
                 f"Frame {result.sequence} • {1000 * (now - result.captured):.0f} ms old • "
                 f"Detector {result.inference_ms:.0f} ms")
