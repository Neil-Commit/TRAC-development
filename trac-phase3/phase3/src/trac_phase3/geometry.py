from __future__ import annotations
import math


def differential_wheel_speeds(forward_mps: float, turn_rps: float,
                              wheel_radius_m: float, track_width_m: float) -> tuple[float, float]:
    """Return left/right wheel angular velocities (rad/s)."""
    if not all(math.isfinite(v) for v in (forward_mps, turn_rps, wheel_radius_m, track_width_m)):
        raise ValueError("wheel inputs must be finite")
    if wheel_radius_m <= 0 or track_width_m <= 0:
        raise ValueError("wheel radius and track width must be positive")
    return ((forward_mps - turn_rps * track_width_m / 2) / wheel_radius_m,
            (forward_mps + turn_rps * track_width_m / 2) / wheel_radius_m)


def bgra_to_bgr(raw: bytes, width: int, height: int):
    import cv2
    import numpy as np
    if width <= 0 or height <= 0 or len(raw) != width * height * 4:
        raise ValueError("Webots camera buffer size does not match BGRA dimensions")
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)

