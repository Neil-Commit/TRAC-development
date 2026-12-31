"""Offline Pi preflight. No serial writes, capture or microphone recording."""
from pathlib import Path
import argparse
import importlib
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trac_phase3.registry import PI_PRESETS, load_config
from trac_phase3.workers.tracking_adapter import build_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi-preset", choices=PI_PRESETS)
    cfg = load_config(profile="pi-sensors", pi_preset=parser.parse_args().pi_preset)
    print(platform.platform(), platform.machine(), sys.version)
    failures = []
    if platform.machine() != "aarch64" or not (3, 10) <= sys.version_info[:2] < (3, 13):
        failures.append("Expected aarch64 and Python 3.10-3.12")
    for name in ("picamera2", "libcamera", "cv2", "mediapipe", "sounddevice", "vosk", "serial"):
        try:
            module = importlib.import_module(name)
            print(name, getattr(module, "__version__", module.__file__))
            if name == "cv2":
                module.aruco.ArucoDetector(module.aruco.getPredefinedDictionary(module.aruco.DICT_APRILTAG_36h11))
            if name == "sounddevice":
                print(module.query_devices())
        except Exception as exc:
            failures.append(f"{name} {exc}")
    try:
        _, pipeline, _ = build_pipeline(cfg)
        pipeline.close()
    except Exception as exc:
        failures.append(f"Calibration/pose startup {exc}")
    try:
        sys.path.insert(0, str(cfg["phase1_root"]))
        from src.config_loader import load_all
        from src.recognizer import VoskBackend
        from src.audio_input import list_input_devices
        app = load_all(cfg["phase1_root"] / "config")
        VoskBackend(app.settings.model_path, app.settings, app.commands)
        import sounddevice
        matches = [d for d in list_input_devices() if cfg["microphone"] and
                   cfg["microphone"].casefold() in d.name.casefold()]
        if len(matches) != 1:
            raise ValueError("Configure a unique microphone name")
        sounddevice.check_input_settings(device=matches[0].index, channels=1, dtype="int16",
                                         samplerate=app.settings.audio.sample_rate)
    except Exception as exc:
        failures.append(f"Voice startup {exc}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("Pi prerequisites available. Camera acquisition and timing still require trials.")


if __name__ == "__main__":
    main()
