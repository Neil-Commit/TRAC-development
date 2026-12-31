from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic
from .dashboard import Dashboard
from .registry import DEFAULT_CONFIG, PI_PRESETS, PROFILES, load_config
from .runtime import SupervisorRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Local TRAC simulation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--input", choices=("webcam", "webots"))
    selection.add_argument("--profile", metavar="{" + ",".join(PROFILES) + "}")
    parser.add_argument("--camera-profile", help="Webots camera preset, e.g. imx708-wide-1080p")
    parser.add_argument("--pi-preset", choices=PI_PRESETS)
    parser.add_argument("--launch-webots", type=Path, metavar="EXE", help="Start the matching cabinet world")
    parser.add_argument("--microphone", help="Input device index or name")
    parser.add_argument("--list-microphones", action="store_true")
    parser.add_argument("--telemetry", action="store_true", help="Print compact status once per second")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--person-detector-model", type=Path,
                        help="OpenCV Zoo ONNX model for the diagnostic person comparison")
    args = parser.parse_args()
    profile = args.profile or ({"webcam": "laptop", "webots": "webots"}.get(args.input))
    if profile == "webots-camera":
        parser.error("The old camera profile was retired. Use --profile webots with optional --person-detector-model.")
    if profile is not None and profile not in PROFILES:
        parser.error("Unknown profile. Choose " + ", ".join(PROFILES) + ".")
    if args.launch_webots and (profile != "webots" or not args.launch_webots.is_file()):
        parser.error("--launch-webots requires --profile webots and a Webots executable")
    try:
        cfg = load_config(args.config, profile, args.camera_profile, args.pi_preset)
    except ValueError as exc:
        parser.error(str(exc))
    if args.launch_webots and not cfg.get("camera_profile"):
        parser.error("Choose a camera preset to launch Webots with a custom configuration")
    if args.person_detector_model is not None:
        if profile not in ("webots", "laptop") or args.headless or not cfg["preview"]:
            parser.error("Person diagnostics require the Webots or laptop dashboard.")
        model = args.person_detector_model.resolve()
        if model.suffix.lower() != ".onnx" or not model.is_file():
            parser.error("Supply a local OpenCV Zoo .onnx model file.")
        cfg["person_detector_model"] = model
    if args.list_microphones:
        from .audio_devices import devices
        for device in devices(cfg):
            print(device.index, device.label)
        return
    if args.microphone is not None:
        from .audio_devices import selection
        cfg["microphone"] = selection(args.microphone)
    if args.headless:
        cfg["preview"] = False
    runtime = SupervisorRuntime(cfg)
    ui = None if args.headless else Dashboard(runtime)
    runtime.start()
    try:
        if args.launch_webots:
            import os
            import subprocess
            world = DEFAULT_CONFIG.parent.parent / "webots/worlds/trac_cabinet.wbt"
            env = dict(os.environ, TRAC_CAMERA_PROFILE=cfg["camera_profile"])
            subprocess.Popen([str(args.launch_webots.resolve()), str(world)], env=env)
        if ui:
            ui.window.mainloop()
        else:
            last_status = 0.
            while True:
                runtime.thread.join(.1)
                snapshot, lines = runtime.read()
                if args.telemetry and snapshot and monotonic() - last_status >= 1:
                    from .telemetry import status
                    last_status = monotonic()
                    print(status(runtime, snapshot), flush=True)
                for source, line in lines:
                    print(source, line, flush=True)
                if not runtime.thread.is_alive():
                    raise RuntimeError("Supervisor terminated")
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
