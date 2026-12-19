from __future__ import annotations

import argparse
from pathlib import Path
from queue import Empty
from time import monotonic
from .registry import DEFAULT_CONFIG, load_config
from .runtime import SupervisorRuntime


class Dashboard:
    """Show supervisor decisions and forward operator requests to the runtime."""

    def __init__(self, runtime: SupervisorRuntime):
        import tkinter as tk
        from tkinter import ttk
        self.runtime = runtime
        self.window = root = tk.Tk()
        root.title("TRAC  /  Supervisor · Simulation")
        root.geometry("1240x840")
        root.minsize(940, 680)
        root.configure(bg="#101921")
        header = tk.Frame(root, bg="#101921")
        header.pack(fill="x", padx=14, pady=10)
        self.title = tk.Label(header, font=("Segoe UI", 15, "bold"), bg="#101921", fg="#ffcd77",
                              text="TRAC  /  Starting · wheels stopped")
        self.title.pack(side="left")
        tk.Button(header, text="EMERGENCY STOP", bg="#b62e36", fg="white", padx=14,
                  command=lambda: runtime.request("emergency")).pack(side="right")
        ttk.Button(header, text="Reset stop", command=lambda: runtime.request("reset")).pack(side="right", padx=8)
        upper = tk.Frame(root, bg="#101921")
        upper.pack(fill="x", padx=14)
        self.preview = tk.Label(upper, bg="#172731", fg="white", text="Waiting for camera")
        self.preview.pack(side="left", fill="both", expand=True)
        panel = tk.Frame(upper, bg="#182832", padx=14, pady=10)
        panel.pack(side="right", fill="both", expand=True, padx=(10, 0))
        self.detail = tk.Label(panel, justify="left", anchor="nw", font=("Consolas", 10), height=17,
                               width=58, bg="#182832", fg="#d7e9ed", wraplength=490)
        self.detail.pack(fill="both", expand=True)
        for name in runtime.workers:
            ttk.Button(panel, text="Restart " + name,
                       command=lambda n=name: runtime.request(n)).pack(side="left", padx=3)
        body = ttk.Panedwindow(root, orient="vertical")
        body.pack(fill="both", expand=True, padx=14, pady=10)
        tabs = ttk.Notebook(body)
        body.add(tabs, weight=2)
        self.boxes = {}
        for name in (*runtime.workers, "actuator", "supervisor"):
            box = self.make_log(tabs, 7)
            tabs.add(box, text="  " + name.title() + "  ")
            self.boxes[name] = box
        central = ttk.LabelFrame(body, text="Central execution log")
        body.add(central, weight=3)
        self.central = self.make_log(central, 8)
        self.central.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        root.after(50, self.pump)

    @staticmethod
    def make_log(parent, height):
        import tkinter as tk
        return tk.Text(parent, bg="#101921", fg="#a8e4d7", state="disabled", font=("Consolas", 10),
                       wrap="word", padx=10, pady=6, height=height, borderwidth=0)

    @staticmethod
    def append(box, line):
        box.configure(state="normal")
        box.insert("end", line + "\n")
        box.delete("1.0", "end-300lines")
        box.see("end")
        box.configure(state="disabled")

    def pump(self) -> None:
        import tkinter as tk
        snapshot, entries = self.runtime.read()
        for source, line in entries:
            self.append(self.boxes[source], line)
            if source == "supervisor":
                self.append(self.central, line)
        now = monotonic()
        if snapshot is None:
            self.title.configure(text="TRAC  /  Stopped · waiting for supervisor", fg="#ffcd77")
        else:
            d, health, samples, intent, response, rates, emergency, drops = snapshot
            self.title.configure(text=f"TRAC   #{d.decision_id}   {d.reason[:54]}",
                                 fg="#68e0b6" if d.motion_authorized else "#ffcd77")
            rows = [f"{k:10} {h.state.value:9}  age {now-h.last_event:.2f}s  restart {h.restarts}"
                    if h.last_event else f"{k:10} {h.state.value}" for k, h in health.items()]
            if "lidar" not in health:
                rows.append("lidar      DISABLED")
            rows.extend(f"{k}  {h.error[:52]}" for k, h in health.items() if h.error)
            t = samples.get("tracking")
            if t:
                p = t.payload
                rows.extend([f"Tag {p.tag_id}   {p.status}   {now-t.timestamp_monotonic:.3f}s",
                             f"{p.reason}   replaced events {drops}"])
            rows.extend([f"Voice  {intent or 'No command yet'}", response,
                         f"Compartment  {d.compartment or 'none'}   Emergency  {emergency}",
                         "Blocked by  " + (", ".join(d.blocking_sources) or "none"),
                         f"Command  {d.forward_mps:.2f} m/s   {d.turn_rps:.2f} rad/s",
                         f"Wheel targets L/R  {rates[0]:.2f} / {rates[1]:.2f} rad/s"])
            self.detail.configure(text="\n".join(rows))
        if self.runtime.preview is not None:
            try:
                img = self.runtime.preview.get_nowait()
                self.preview.image = tk.PhotoImage(data=img, format="PPM")
                self.preview.configure(image=self.preview.image, text="")
            except Empty:
                pass
        self.window.after(100, self.pump)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local TRAC simulation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", choices=("webcam", "webots"))
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.input:
        cfg["input"] = args.input
        cfg["actuator"] = "simulated" if args.input == "webcam" else "webots"
    runtime = SupervisorRuntime(cfg)
    ui = None if args.headless else Dashboard(runtime)
    runtime.start()
    try:
        if ui:
            ui.window.mainloop()
        else:
            while True:
                runtime.thread.join(.1)
                for source, line in runtime.read()[1]:
                    print(source, line, flush=True)
                if not runtime.thread.is_alive():
                    raise RuntimeError("Supervisor terminated")
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
