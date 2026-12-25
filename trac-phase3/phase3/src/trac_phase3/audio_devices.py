"""Use the same device enumeration as standalone Phase 1.1."""
import sys


def devices(cfg):
    root = cfg["phase1_root"]
    sys.path.insert(0, str(root))
    try:
        from src.audio_input import list_input_devices
        return list_input_devices()
    finally:
        sys.path.remove(str(root))


def selection(value):
    return int(value) if str(value).isdigit() else value
