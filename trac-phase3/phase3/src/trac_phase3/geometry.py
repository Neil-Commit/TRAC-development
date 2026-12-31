from __future__ import annotations
import json
import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def model_geometry():
    path = Path(__file__).resolve().parents[2] / "config/supervisor.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return cfg["wheel_geometry"], cfg["cabinet_geometry"]


def validate_geometry(cfg):
    wheels, body = model_geometry()
    if cfg["wheel_geometry"] != wheels or cfg["cabinet_geometry"] != body:
        raise ValueError("Supervisor and Webots geometry differ")
    if not all(type(x) in (float, int) and math.isfinite(x) and x > 0
               for group in (wheels, body) for x in group.values()):
        raise ValueError("Invalid robot dimensions")
    if (wheels["track_width_m"] + .083 > body["width_m"]
            or body["caster_offset_m"] + .045 > body["length_m"] / 2
            or body["camera_height_m"] <= body["roof_height_m"]
            or body["camera_forward_m"] >= body["length_m"] / 2
            or cfg["compartments"]["travel_m"] >= body["drawer_depth_m"]
            or body["drawer_depth_m"] + body["drawer_inset_m"] >= body["length_m"]):
        raise ValueError("Cabinet clearance exceeded")


def ramp_wheels(previous, target, increment):
    scale = 1.
    for old, new in zip(previous, target):
        if old * new < 0:
            return (0., 0.)
        if abs(new) > abs(old) + increment:
            scale = min(scale, (abs(old) + increment) / abs(new))
    return tuple(rate * scale for rate in target)


def differential_wheel_speeds(forward_mps: float, turn_rps: float,
                              wheel_radius_m: float, track_width_m: float, max_wheel_rps=None) -> tuple[float, float]:
    """Return left/right wheel angular velocities (rad/s)."""
    if not all(math.isfinite(v) for v in (forward_mps, turn_rps, wheel_radius_m, track_width_m)):
        raise ValueError("wheel inputs must be finite")
    if wheel_radius_m <= 0 or track_width_m <= 0:
        raise ValueError("wheel radius and track width must be positive")
    left = (forward_mps - turn_rps * track_width_m / 2) / wheel_radius_m
    right = (forward_mps + turn_rps * track_width_m / 2) / wheel_radius_m
    if max_wheel_rps is not None:
        if not math.isfinite(max_wheel_rps) or max_wheel_rps <= 0:
            raise ValueError("Invalid wheel speed limit")
        scale = max(1., abs(left) / max_wheel_rps, abs(right) / max_wheel_rps)
        return left / scale, right / scale
    return left, right


def bgra_to_bgr(raw: bytes, width: int, height: int):
    import cv2
    import numpy as np
    if width <= 0 or height <= 0 or len(raw) != width * height * 4:
        raise ValueError("Webots camera buffer size does not match BGRA dimensions")
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)

