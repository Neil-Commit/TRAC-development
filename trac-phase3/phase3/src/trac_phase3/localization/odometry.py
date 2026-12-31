from collections import deque
from math import dist, pi, remainder

from .base import LocalizationSample
from ..contracts import number


MATCH_S = .050


class Odometry:
    def __init__(self):
        self.samples = deque(maxlen=64)
        self.offset_ms = None
        self.method = "unavailable"

    def observe(self, sample, session, now):
        if (not isinstance(sample, LocalizationSample) or sample.valid is not True
                or not all(map(number, (sample.timestamp, sample.x_m, sample.y_m, sample.yaw_rad, now)))
                or abs(sample.yaw_rad) > pi):
            raise ValueError("LOCALIZATION_INVALID")
        if type(sample.session) is not int or sample.session != session or session <= 0:
            raise ValueError("LOCALIZATION_SESSION_CHANGED")
        if type(sample.sequence) is not int or sample.sequence < 1:
            raise ValueError("LOCALIZATION_SEQUENCE_ERROR")
        age = now - sample.timestamp
        if not 0 <= age < .50:
            code = "STALE" if age >= .50 else "TIMESTAMP_ERROR"
            raise ValueError(f"LOCALIZATION_{code} age={age:.4f}s")
        if self.samples:
            prev = self.samples[-1]
            if prev == sample:
                return
            dt = sample.timestamp - prev.timestamp
            if prev.session != session:
                raise ValueError("LOCALIZATION_SESSION_CHANGED")
            if sample.sequence <= prev.sequence:
                raise ValueError(f"LOCALIZATION_SEQUENCE_ERROR {prev.sequence} to {sample.sequence}")
            if not 0 < dt < .50:
                raise ValueError(f"LOCALIZATION_TIMESTAMP_ERROR dt={dt:.4f}s")
            distance = dist(prev.position_xy, sample.position_xy)
            yaw = abs(remainder(sample.yaw_rad - prev.yaw_rad, 2*pi))
            if distance > 1.0 * dt + .01:
                raise ValueError(f"LOCALIZATION_POSITION_JUMP {distance:.4f}m in {dt:.4f}s")
            if yaw > 2. * dt + .02:
                raise ValueError(f"LOCALIZATION_YAW_JUMP {yaw:.4f}rad in {dt:.4f}s")
        self.samples.append(sample)

    def at_capture(self, stamp):
        self.method, self.offset_ms = "unavailable", None
        if not self.samples or not number(stamp):
            return None
        left = next((s for s in reversed(self.samples) if s.timestamp <= stamp), None)
        right = next((s for s in self.samples if s.timestamp >= stamp), None)
        nearest = min((s for s in (left, right) if s), key=lambda s: abs(s.timestamp - stamp))
        self.offset_ms = (nearest.timestamp - stamp)*1000
        if abs(self.offset_ms) > MATCH_S*1000 + 1e-8:
            self.method = "unsynchronized"
            return None
        if (left and right and left != right and left.session == right.session
                and max(stamp-left.timestamp, right.timestamp-stamp) <= MATCH_S + 1e-11):
            t = (stamp-left.timestamp)/(right.timestamp-left.timestamp)
            yaw = left.yaw_rad + t*remainder(right.yaw_rad-left.yaw_rad, 2*pi)
            self.method = "interpolated"
            return (left.x_m+t*(right.x_m-left.x_m), left.y_m+t*(right.y_m-left.y_m),
                    remainder(yaw, 2*pi))
        self.method = "exact" if nearest.timestamp == stamp else "nearest"
        return nearest.x_m, nearest.y_m, nearest.yaw_rad
