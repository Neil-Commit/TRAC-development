from dataclasses import dataclass


@dataclass(frozen=True)
class LocalizationSample:
    timestamp: float
    session: int
    sequence: int
    x_m: float
    y_m: float
    yaw_rad: float
    valid: bool = True

    @property
    def position_xy(self):
        return self.x_m, self.y_m
