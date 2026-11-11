
from __future__ import annotations
import queue
import time
import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional

from .audio_input import AudioDevice, AudioError, MicStatus, list_input_devices, pick_device, reinitialize_audio_backend
from .config_loader import AppConfig
from .controller import (CommandOutcome, FalseWakeUpdate, Mode, ModelStatus, Notice, TrialNotice, VoiceController,
                         WakeEvent)
from .event_models import CommandKind, Intent, ListeningState, Tone, tone_for_event, tone_for_state
from .presentation import HeldResult, listening_view, wake_label
from .state_manager import StateSnapshot

COLORS = {  # tone -> (background, foreground)
    Tone.BLUE: ("#2f6fd0", "#ffffff"),
    Tone.YELLOW: ("#e6b800", "#000000"),
    Tone.GREEN: ("#2e9e4f", "#ffffff"),
    Tone.RED: ("#c93a3a", "#ffffff"),
    Tone.GRAY: ("#8a8f98", "#ffffff"),
}
ROW_BG = {Tone.BLUE: "#dce8fa", Tone.GREEN: "#dff3e4", Tone.YELLOW: "#fff4c2", Tone.RED: "#f8d9d9", Tone.GRAY: "#ececec"}
STATUS_BG = {Tone.BLUE: "#dce8fa", Tone.GREEN: "#d6efdc", Tone.YELLOW: "#fff1b8", Tone.RED: "#f6cccc", Tone.GRAY: "#e6e6e6"}
METER_W, METER_H = 320, 18
LOG_LIMIT = 200
RESULT_HOLD_S = 1.6
WAKE_FLASH_S = 1.6
MODE_LABELS = {Mode.USE: "Use mode", Mode.TEST: "Test mode",
               Mode.FALSE_WAKE: "Invalid test"}
KIND_STATE = {CommandKind.ACCEPTED: ListeningState.COMMAND_ACCEPTED, CommandKind.REJECTED: ListeningState.COMMAND_REJECTED,
              CommandKind.TIMEOUT: ListeningState.COMMAND_TIMEOUT}


def _pct(value: Optional[float]) -> str:
    return "\u2014" if value is None else f"{value:.1f}%"


class Dashboard:
    def __init__(self, root: tk.Tk, controller: VoiceController, config: AppConfig):
        self.root = root
        self.controller = controller
        self.config = config
        self.mode = Mode.USE
        self._devices: List[AudioDevice] = []
        self._meter_level = 0.0
        self._held: Optional[HeldResult] = None
        self._held_until = 0.0
        self._wake_flash_until = 0.0
        self._expected_by_label: Dict[str, Intent] = {s.display_phrase: s.intent for s in config.commands.commands}

        root.title("TRAC Phase 1.1 \u2014 Wake-Word Voice Command Simulator")
        root.minsize(960, 880)
        self._build()
        root.bind_all("<Return>", self._on_return)
        self._populate_devices()
        self._show_snapshot(self.controller.snapshot)
        self._refresh_metrics()
        self._tick_meter()
        self._tick_mic()
        self._tick_listening()
        self._poll_updates()
        root.protocol("WM_DELETE_WINDOW", self.close)

    #==============================================================================layout
    def _chip(self, parent, text="", width=22) -> tk.Label:
        return tk.Label(parent, text=text, width=width, anchor="w", padx=8, pady=3, font=("TkDefaultFont", 10, "bold"))

    def _set_chip(self, chip: tk.Label, text: str, tone: Tone) -> None:
        bg, fg = COLORS[tone]
        chip.config(text=text, bg=bg, fg=fg)

    def _build(self) -> None:
        pad = {"padx": 8, "pady": 3}
        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        r = 0

        tk.Label(outer, text="TRAC PHASE 1.1 \u2014 @nealneil for the UI on this one lel", bg="#2b3a55", fg="white",
                 pady=4, font=("TkDefaultFont", 10, "bold")).grid(row=r, column=0, sticky="ew", pady=(0, 6))
        r += 1

        #============================================================================== MIC
        mic = ttk.LabelFrame(outer, text="The Microphone")
        mic.grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        mic.columnconfigure(1, weight=1)
        ttk.Label(mic, text="Input device:").grid(row=0, column=0, sticky="w", **pad)
        self.device_box = ttk.Combobox(mic, state="readonly", width=60)
        self.device_box.grid(row=0, column=1, sticky="ew", **pad)
        self.device_box.bind("<<ComboboxSelected>>", self._on_device_selected)
        ttk.Button(mic, text="Refresh", command=self._refresh_devices, takefocus=False).grid(row=0, column=2, **pad)
        self.mic_status = tk.Label(mic, text="", anchor="w", padx=8, pady=2, font=("TkDefaultFont", 10, "bold"))
        self.mic_status.grid(row=1, column=0, columnspan=3, sticky="ew", **pad)
        ttk.Label(mic, text="Level:").grid(row=2, column=0, sticky="w", **pad)
        self.meter = tk.Canvas(mic, width=METER_W, height=METER_H, bg="#222", highlightthickness=1,
                               highlightbackground="#666")
        self.meter.grid(row=2, column=1, sticky="w", **pad)

        #============================================================================== Mode
        modef = ttk.LabelFrame(outer, text="The Mode")
        modef.grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        self.mode_var = tk.StringVar(value=Mode.USE.value)
        for i, mode in enumerate(Mode):
            ttk.Radiobutton(modef, text=MODE_LABELS[mode], value=mode.value, variable=self.mode_var,
                            command=self._on_mode_changed, takefocus=False).grid(row=0, column=i, **pad)

        self.test_frame = ttk.Frame(modef)
        ttk.Label(self.test_frame, text="1. Expected command:").grid(row=0, column=0, **pad)
        self.expected_box = ttk.Combobox(self.test_frame, state="readonly", width=24, values=list(self._expected_by_label))
        self.expected_box.grid(row=0, column=1, **pad)
        self.expected_box.bind("<<ComboboxSelected>>", lambda e: self.root.focus_set())
        self.start_btn = ttk.Button(self.test_frame, text="2. Start trial (Enter)", command=self._start_trial, takefocus=False)
        self.start_btn.grid(row=0, column=2, **pad)
        ttk.Button(self.test_frame, text="Cancel trial", command=self._cancel_trial, takefocus=False).grid(row=0, column=3, **pad)
        ttk.Button(self.test_frame, text="New test session", command=self._new_session, takefocus=False).grid(row=0, column=4, **pad)
        self.trial_var = tk.StringVar(value="No trial armed. Then say \u201cTRAC\u201d, pause briefly, and the command.")
        ttk.Label(self.test_frame, textvariable=self.trial_var, font=("TkDefaultFont", 10, "bold")).grid(
            row=1, column=0, columnspan=5, sticky="w", **pad)
        self.session_label = ttk.Label(self.test_frame, text="")
        self.session_label.grid(row=2, column=0, columnspan=5, sticky="w", **pad)
        self.test_frame.grid(row=1, column=0, columnspan=3, sticky="w")
        self.test_frame.grid_remove()

        self.fw_frame = ttk.Frame(modef)
        ttk.Label(self.fw_frame, text="Condition:").grid(row=0, column=0, **pad)
        self.condition_box = ttk.Combobox(self.fw_frame, state="readonly", width=26,
                                          values=list(self.config.settings.evaluation.false_wake_conditions))
        self.condition_box.current(0)
        self.condition_box.grid(row=0, column=1, **pad)
        self.condition_box.bind("<<ComboboxSelected>>", lambda e: self.root.focus_set())
        ttk.Button(self.fw_frame, text="Start run", command=self._start_run, takefocus=False).grid(row=0, column=2, **pad)
        ttk.Button(self.fw_frame, text="Stop run", command=self._stop_run, takefocus=False).grid(row=0, column=3, **pad)
        self.run_var = tk.StringVar(value="No run. Say nothing deliberate: every wake event is counted as FALSE.")
        ttk.Label(self.fw_frame, textvariable=self.run_var, font=("TkDefaultFont", 10, "bold")).grid(
            row=1, column=0, columnspan=4, sticky="w", **pad)
        self.fw_frame.grid(row=1, column=0, columnspan=3, sticky="w")
        self.fw_frame.grid_remove()

        #============================================================================== Listening
        listen = ttk.LabelFrame(outer, text="Wake-word or Trigger-word listening")
        listen.grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        listen.columnconfigure(1, weight=1)
        self.listen_chip = tk.Label(listen, text="", anchor="w", padx=10, pady=8, font=("TkDefaultFont", 12, "bold"))
        self.listen_chip.grid(row=0, column=0, columnspan=3, sticky="ew", **pad)
        ttk.Label(listen, text="Cmd window:").grid(row=1, column=0, columnspan=1, sticky="w", **pad)
        self.countdown = ttk.Progressbar(listen, orient="horizontal", mode="determinate",
                                         maximum=self.config.settings.command.timeout_s)
        self.countdown.grid(row=1, column=1, sticky="ew", **pad)
        self.wake_var = tk.StringVar(value="Is TRAC detected?: \u2014")
        ttk.Label(listen, textvariable=self.wake_var, font=("TkDefaultFont", 10, "bold")).grid(
            row=2, column=0, columnspan=2, sticky="w", **pad)
        self.flag_btn = ttk.Button(listen, text="Mark last wake as FALSE", command=self._flag_false, takefocus=False)
        self.flag_btn.grid(row=2, column=2, **pad)
        phrases = " \u00b7 ".join(s.command_phrase for s in self.config.commands.commands)
        ttk.Label(listen, wraplength=900, justify="left",
                  text=f"Mention mo si \u201cTRAC\u201d (or \u201cTrack\u201d), wait for few secs, then one command || "
                       f"Try: {phrases}").grid(
            row=3, column=0, columnspan=3, sticky="w", **pad)

        #============================================================================== Result
        res = ttk.LabelFrame(outer, text="Result")
        res.grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        res.columnconfigure(1, weight=1)
        res.columnconfigure(3, weight=1)
        self.transcript_var = tk.StringVar(value="\u2014")
        self.intent_var = tk.StringVar(value="\u2014")
        self.compartment_var = tk.StringVar(value="None")
        self.action_var = tk.StringVar(value="\u2014")
        self.time_var = tk.StringVar(value="\u2014")

        def row(rr, c, label, var):
            ttk.Label(res, text=label).grid(row=rr, column=c, sticky="w", **pad)
            ttk.Label(res, textvariable=var, font=("TkDefaultFont", 10, "bold")).grid(row=rr, column=c + 1, sticky="w", **pad)

        row(0, 0, "Command transcript:", self.transcript_var)
        row(0, 2, "Recognized intent:", self.intent_var)
        ttk.Label(res, text="Result:").grid(row=1, column=0, sticky="w", **pad)
        self.valid_chip = self._chip(res, "\u2014", 26)
        self.valid_chip.grid(row=1, column=1, sticky="w", **pad)
        self._set_chip(self.valid_chip, "\u2014", Tone.GRAY)
        ttk.Label(res, text="Simulated robot state:").grid(row=1, column=2, sticky="w", **pad)
        self.state_chip = self._chip(res, "STANDBY", 26)
        self.state_chip.grid(row=1, column=3, sticky="w", **pad)
        row(2, 0, "Selected compartment:", self.compartment_var)
        row(2, 2, "Latest response time:", self.time_var)
        ttk.Label(res, text="Simulated action / response:").grid(row=3, column=0, sticky="w", **pad)
        ttk.Label(res, textvariable=self.action_var, wraplength=700, justify="left",
                  font=("TkDefaultFont", 10, "bold")).grid(row=3, column=1, columnspan=3, sticky="w", **pad)
        ttk.Button(res, text="Reset simulated state", command=self._reset_state, takefocus=False).grid(
            row=4, column=3, sticky="e", **pad)

        #============================================================================== Metrics
        met = ttk.LabelFrame(outer, text="Running metrics")
        met.grid(row=r, column=0, sticky="ew", pady=3)
        r += 1
        met.columnconfigure(1, weight=1)
        met.columnconfigure(3, weight=1)
        ttk.Label(met, text="End-to-end command accuracy:").grid(row=0, column=0, sticky="w", **pad)
        self.e2e_chip = self._chip(met, "", 34)
        self.e2e_chip.grid(row=0, column=1, sticky="w", **pad)
        ttk.Label(met, text="Wake-word detection rate:").grid(row=0, column=2, sticky="w", **pad)
        self.wake_rate_chip = self._chip(met, "", 26)
        self.wake_rate_chip.grid(row=0, column=3, sticky="w", **pad)
        ttk.Label(met, text="Post-wake command accuracy:").grid(row=1, column=0, sticky="w", **pad)
        self.post_chip = self._chip(met, "", 34)
        self.post_chip.grid(row=1, column=1, sticky="w", **pad)
        ttk.Label(met, text="False wake events:").grid(row=1, column=2, sticky="w", **pad)
        self.false_chip = self._chip(met, "", 26)
        self.false_chip.grid(row=1, column=3, sticky="w", **pad)

        #============================================================================== Event log
        logf = ttk.LabelFrame(outer, text="Recent command events")
        logf.grid(row=r, column=0, sticky="nsew", pady=3)
        outer.rowconfigure(r, weight=1)
        r += 1
        logf.columnconfigure(0, weight=1)
        logf.rowconfigure(0, weight=1)
        cols = ("time", "mode", "wake", "transcript", "intent", "valid", "state", "ms")
        self.tree = ttk.Treeview(logf, columns=cols, show="headings", height=6)
        for name, width in zip(cols, (75, 50, 55, 150, 190, 50, 150, 55)):
            self.tree.heading(name, text=name.upper())
            self.tree.column(name, width=width, anchor="w")
        for tone, bg in ROW_BG.items():
            self.tree.tag_configure(tone.value, background=bg)
        scroll = ttk.Scrollbar(logf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        self.status_var = tk.StringVar(value="Loading speech model\u2026")
        self.status_bar = tk.Label(outer, textvariable=self.status_var, anchor="w", justify="left", wraplength=920,
                                   padx=6, pady=3, bg=STATUS_BG[Tone.GRAY])
        self.status_bar.grid(row=r, column=0, sticky="ew", pady=(4, 0))

    #============================================================================== devices
    def _populate_devices(self, keep_name: Optional[str] = None) -> None:
        try:
            self._devices = list_input_devices()
        except AudioError as exc:
            self._devices = []
            self._set_status(str(exc), Tone.RED)
        self.device_box["values"] = [d.label for d in self._devices]
        if not self._devices:
            self.device_box.set("")
            return
        chosen = pick_device(self._devices, keep_name) if keep_name else None
        if chosen is None:
            configured = self.config.settings.audio.device
            chosen = pick_device(self._devices, configured)
            if chosen is None:
                self._set_status(f"Configured microphone {configured!r} not found; using the default.", Tone.YELLOW)
                chosen = pick_device(self._devices, None)
        self.device_box.current(self._devices.index(chosen))
        self._open_device(chosen)

    def _open_device(self, device: AudioDevice) -> None:
        try:
            self.controller.capture.open(device)
        except AudioError as exc:
            self._set_status(str(exc), Tone.RED)

    def _on_device_selected(self, _event=None) -> None:
        index = self.device_box.current()
        if 0 <= index < len(self._devices):
            self._open_device(self._devices[index])
        self.root.focus_set()

    def _refresh_devices(self) -> None:
        keep = self.controller.capture.device_name or None
        self.controller.capture.close()
        reinitialize_audio_backend()
        self._populate_devices(keep_name=keep)
        self.root.focus_set()

    #============================================================================== ticks
    def _tick_meter(self) -> None:
        level = self.controller.capture.level
        self._meter_level = level if level > self._meter_level else self._meter_level * 0.85 + level * 0.15
        self.meter.delete("all")
        colour = "#2e9e4f" if self._meter_level < 0.7 else "#e6b800" if self._meter_level < 0.9 else "#c93a3a"
        self.meter.create_rectangle(0, 0, int(METER_W * self._meter_level), METER_H, fill=colour, outline="")
        self.root.after(50, self._tick_meter)

    def _tick_mic(self) -> None:
        cap = self.controller.capture
        tone = {MicStatus.CONNECTED: Tone.GREEN, MicStatus.NO_DEVICE: Tone.GRAY}.get(cap.status, Tone.RED)
        self._set_chip(self.mic_status, cap.status_message, tone)
        self.root.after(500, self._tick_mic)

    def _tick_listening(self) -> None:
        self._refresh_listening()
        self._refresh_trial_label()
        self._refresh_run_label()
        self.root.after(100, self._tick_listening)

    def _refresh_listening(self) -> None:
        now = time.monotonic()
        snap = self.controller.listening_snapshot()
        if self._held is not None and now >= self._held_until:
            self._held = None
        if snap.state in (ListeningState.WAKE_DETECTED, ListeningState.COMMAND_LISTENING):
            self._held = None
        view = listening_view(
            model_ready=snap.model_ready, mic_status=snap.mic_status, state=snap.state, wake_word=snap.wake_word,
            command_remaining_s=snap.command_remaining_s, cooldown_remaining_s=snap.cooldown_remaining_s,
            held=self._held)
        if now < self._wake_flash_until and view.tone == Tone.BLUE:
            view = type(view)(view.text, Tone.YELLOW)
        self._set_chip(self.listen_chip, view.text, view.tone)
        #self.lamp.itemconfig(self._lamp_item, fill=COLORS[view.tone][0])
        self.countdown["value"] = snap.command_remaining_s

    def _refresh_trial_label(self) -> None:
        if self.mode != Mode.TEST:
            return
        status = self.controller.trial_status()
        if status is None:
            return
        spec = next(s for s in self.config.commands.commands if s.intent == status.expected)
        if status.wake_detected:
            text = f"Wake word heard \u2014 now say \u201c{spec.command_phrase}\u201d\u2026"
        elif status.wait_s > 0:
            text = f"Armed for \u201c{spec.display_phrase}\u201d \u2014 wait for the blue light ({status.wait_s:.1f} s)\u2026"
        else:
            text = f"Armed \u2014 say \u201cTRAC\u201d, pause, then \u201c{spec.command_phrase}\u201d  ({status.remaining_s:.1f} s left)"
        self.trial_var.set(text)

    def _refresh_run_label(self) -> None:
        if self.mode != Mode.FALSE_WAKE:
            return
        snap = self.controller.false_wake_snapshot()
        if snap.run_active:
            minutes, seconds = divmod(int(snap.run_elapsed_s), 60)
            rate = "\u2014" if snap.per_hour is None else f"{snap.per_hour:.1f}"
            self.run_var.set(f"Run active {minutes:02d}:{seconds:02d} \u2014 {snap.run_count} false wake(s), {rate} per hour")

    def _poll_updates(self) -> None:
        self.poll_once()
        self.root.after(40, self._poll_updates)

    def poll_once(self) -> None:
        """Apply all pending controller updates (public so tests can drive the UI)."""
        while True:
            try:
                update = self.controller.updates.get_nowait()
            except queue.Empty:
                return
            if isinstance(update, ModelStatus):
                self._set_status(update.message, Tone.GREEN if update.ready else Tone.RED)
            elif isinstance(update, WakeEvent):
                self._apply_wake(update)
            elif isinstance(update, CommandOutcome):
                self._apply_outcome(update)
            elif isinstance(update, TrialNotice):
                self._apply_trial_notice(update)
            elif isinstance(update, FalseWakeUpdate):
                self._apply_false_wake(update)
            elif isinstance(update, Notice):
                self._set_status(update.message, update.tone)

    #============================================================================== modes
    def _on_mode_changed(self) -> None:
        self.mode = Mode(self.mode_var.get())
        self.controller.set_mode(self.mode)
        self.test_frame.grid() if self.mode == Mode.TEST else self.test_frame.grid_remove()
        self.fw_frame.grid() if self.mode == Mode.FALSE_WAKE else self.fw_frame.grid_remove()
        self._refresh_metrics()
        self.root.focus_set()

    def _expected_intent(self) -> Optional[Intent]:
        return self._expected_by_label.get(self.expected_box.get())

    def _start_trial(self) -> None:
        expected = self._expected_intent()
        if expected is None:
            self._set_status("Test mode: select the expected command first.", Tone.YELLOW)
            return
        error = self.controller.arm_trial(expected)
        if error:
            self._set_status(error, Tone.YELLOW)
        else:
            self._set_status("Trial armed \u2014 say the wake word, pause briefly, then the command.", Tone.BLUE)
        self.root.focus_set()

    def _on_return(self, _event) -> None:
        if self.mode == Mode.TEST and isinstance(self.root.focus_get(), (tk.Tk, tk.Toplevel, type(None))):
            self._start_trial()

    def _cancel_trial(self) -> None:
        if not self.controller.cancel_trial():
            self._set_status("No trial is armed.", Tone.GRAY)
        self.root.focus_set()

    def _new_session(self) -> None:
        self.controller.new_test_session()
        self._refresh_metrics()
        self.trial_var.set("No trial armed. Then say \u201cTRAC\u201d, pause briefly, and the command.")
        self._set_status(f"Started test session {self.controller.session_id}.", Tone.GREEN)
        self.root.focus_set()

    def _start_run(self) -> None:
        error = self.controller.start_false_wake_run(self.condition_box.get())
        if error:
            self._set_status(error, Tone.YELLOW)
        else:
            self._set_status("False-wake run started. Leave the microphone running; every wake event counts as false.", Tone.BLUE)
        self.root.focus_set()

    def _stop_run(self) -> None:
        final = self.controller.stop_false_wake_run()
        if final is None:
            self._set_status("No run is active.", Tone.GRAY)
        else:
            rate = "n/a" if final.per_hour is None else f"{final.per_hour:.1f}"
            minutes, seconds = divmod(int(final.run_elapsed_s), 60)
            self.run_var.set(f"Run finished: {final.run_count} false wake(s) in {minutes:02d}:{seconds:02d} ({rate} per hour)")
            self._set_status("False-wake run saved to false_wake_runs.csv.", Tone.GREEN)
        self.root.focus_set()

    def _flag_false(self) -> None:
        error = self.controller.flag_last_wake_false()
        self._refresh_metrics()
        self._set_status(error or "Last wake event counted as a false wake.", Tone.YELLOW if error else Tone.GREEN)

    def _reset_state(self) -> None:
        self._show_snapshot(self.controller.reset_state())
        self._set_status("Simulated robot state reset to STANDBY.", Tone.GRAY)

    #============================================================================== results
    def _show_snapshot(self, snap: StateSnapshot) -> None:
        self._set_chip(self.state_chip, snap.state.value, tone_for_state(snap.state))
        comp = snap.selected_compartment
        self.compartment_var.set(f"{comp.label} ({comp.category})" if comp else "None")

    def _apply_wake(self, wake: WakeEvent) -> None:
        self.wake_var.set(f"TRAC is mentioned: \u201c{wake_label(wake.word)}\u201d at {wake.timestamp[11:19]}")
        self._wake_flash_until = time.monotonic() + WAKE_FLASH_S
        self._refresh_listening()

    def _apply_outcome(self, out: CommandOutcome) -> None:
        p = out.processed
        ev = p.event
        self.transcript_var.set(f"\u201c{p.transcript}\u201d" if p.transcript else "(nothing heard)")
        self.intent_var.set(ev.intent.value if ev.intent else "\u2014")
        label = "VALID" if ev.valid else ("TIMEOUT" if p.kind == CommandKind.TIMEOUT else "INVALID")
        self._set_chip(self.valid_chip, label, tone_for_event(ev))
        self._show_snapshot(p.snapshot)
        self.action_var.set(p.response_text)
        self.time_var.set(f"{out.response_time_ms:.0f} ms")
        self._held = HeldResult(KIND_STATE[p.kind], p.intent, p.response_text)
        self._held_until = time.monotonic() + RESULT_HOLD_S
        self._refresh_listening()
        self._add_log_row(out)
        self._refresh_metrics()
        if out.log_error:
            self._set_status(out.log_error, Tone.RED)
        elif out.trial is not None:
            t = out.trial
            self._set_status(f"Trial {t.trial_number}: {t.result}"
                             + (f" ({t.failure_reason})" if t.failure_reason else "")
                             + f" \u2014 expected {t.expected_intent.value}.",
                             Tone.GREEN if t.result == "PASS" else Tone.RED)
            self.trial_var.set("Trial complete. Select/keep the expected command and press Start trial for the next one.")

    def _apply_trial_notice(self, note: TrialNotice) -> None:
        self._set_status(note.message, note.tone)
        self._refresh_metrics()
        if note.trial is not None and note.trial.result == "FAIL":
            self.tree.insert("", 0, tags=(Tone.RED.value,), values=(
                note.trial.timestamp[11:19], "test", "\u2014", "\u2014", "WAKE_MISSED", "no", "\u2014", "\u2014"))
        self.trial_var.set("No trial armed. Then say \u201cTRAC\u201d, pause briefly, and the command.")

    def _apply_false_wake(self, snap: FalseWakeUpdate) -> None:
        self._refresh_metrics()

    def _refresh_metrics(self) -> None:
        m = self.controller.metrics_snapshot()
        target = self.config.settings.evaluation.target_accuracy_percent
        e2e = m.end_to_end_accuracy
        if e2e is None:
            self._set_chip(self.e2e_chip, f"\u2014  (target \u2265 {target:g}%)", Tone.GRAY)
        else:
            self._set_chip(self.e2e_chip, f"{e2e:.1f}%  ({m.correct_intents}/{m.total_trials})  target \u2265 {target:g}%",
                           Tone.GREEN if e2e >= target else Tone.RED)
        self._set_chip(self.wake_rate_chip, "\u2014" if m.wake_rate is None else f"{m.wake_rate:.1f}%  ({m.wake_detections}/{m.total_trials})",
                       Tone.GRAY if m.wake_rate is None else Tone.BLUE)
        self._set_chip(self.post_chip, "\u2014" if m.post_wake_accuracy is None else
                       f"{m.post_wake_accuracy:.1f}%  ({m.correct_intents}/{m.wake_detections})",
                       Tone.GRAY if m.post_wake_accuracy is None else Tone.BLUE)
        total = self.controller.false_wake_snapshot().total
        self._set_chip(self.false_chip, str(total), Tone.GRAY if total == 0 else Tone.RED)
        self.session_label.config(text=f"Session {self.controller.session_id}")

    def _add_log_row(self, out: CommandOutcome) -> None:
        p = out.processed
        ev = p.event
        tone = tone_for_event(ev)
        values = (ev.timestamp[11:19], out.mode.value, wake_label(ev.wake_word),
                  p.transcript or ("(timeout)" if p.kind == CommandKind.TIMEOUT else "\u2014"),
                  ev.intent.value if ev.intent else ("TIMEOUT" if p.kind == CommandKind.TIMEOUT else "REJECTED"),
                  "yes" if ev.valid else "no", p.snapshot.state.value, f"{out.response_time_ms:.0f}")
        self.tree.insert("", 0, values=values, tags=(tone.value,))
        for extra in self.tree.get_children()[LOG_LIMIT:]:
            self.tree.delete(extra)

    def _set_status(self, text: str, tone: Tone) -> None:
        self.status_var.set(text)
        self.status_bar.config(bg=STATUS_BG[tone])

    #============================================================================== shutdown
    def close(self) -> None:
        self.controller.shutdown()
        self.root.destroy()
