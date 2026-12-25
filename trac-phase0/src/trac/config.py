from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "trac_config.yaml"
APRILTAG_36H11_ID_COUNT = 587  


class ConfigError(ValueError):
    """Raised if configuration file is missing, malformed, or invalid."""


_TYPE_CHECKS = {
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "str": (str,),
}


def _check_types(obj: Any, section: str) -> None:
    for f in fields(obj):
        value = getattr(obj, f.name)
        allowed = _TYPE_CHECKS[str(f.type)]
        if isinstance(value, bool) and bool not in allowed:
            raise ConfigError(f"{section}.{f.name} must be {f.type}, got bool")
        if not isinstance(value, allowed):
            raise ConfigError(f"{section}.{f.name} must be {f.type}, got {type(value).__name__}")
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"{section}.{f.name} must be finite")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)

@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    disable_autofocus: bool = True
    def validate(self) -> None:
        _check_types(self, "camera")
        _require(self.index >= 0, "camera.index must be >= 0")
        _require(self.width > 0 and self.height > 0, "camera.width/height must be positive")


@dataclass(frozen=True)
class TagConfig:
    assigned_id: int = 0
    size_mm: float = 100.0
    refinement: str = "apriltag"
    fallback_enabled: bool = False
    roi_expiry_s: float = 0.30
    roi_padding_factor: float = 3.0

    @property
    def size_m(self) -> float:
        return self.size_mm / 1000.0

    def validate(self) -> None:
        _check_types(self, "tag")
        _require(
            0 <= self.assigned_id < APRILTAG_36H11_ID_COUNT,
            f"tag.assigned_id must be in 0..{APRILTAG_36H11_ID_COUNT - 1} for DICT_APRILTAG_36h11",
        )
        _require(self.size_mm > 0, "tag.size_mm must be positive")
        _require(self.refinement in ("apriltag", "subpix", "none"), "Unknown tag refinement")
        _require(0 <= self.roi_expiry_s <= .5, "tag.roi_expiry_s must be 0..0.5")
        _require(1 <= self.roi_padding_factor <= 6, "tag.roi_padding_factor must be 1..6")


@dataclass(frozen=True)
class CalibrationConfig:
    file: str = "calibration/camera_calibration.json"
    max_rms_error_px: float = 1.5
    chessboard_cols: int = 9
    chessboard_rows: int = 6
    square_size_mm: float = 25.0
    min_captures: int = 15

    @property
    def path(self) -> Path:
        p = Path(self.file)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def square_size_m(self) -> float:
        return self.square_size_mm / 1000.0

    def validate(self) -> None:
        _check_types(self, "calibration")
        _require(self.max_rms_error_px > 0, "calibration.max_rms_error_px must be positive")
        _require(
            self.chessboard_cols >= 3 and self.chessboard_rows >= 3,
            "calibration.chessboard_cols/rows must be >= 3 (inner corners)",
        )
        _require(
            self.chessboard_cols != self.chessboard_rows,
            "calibration.chessboard_cols and rows must differ (square patterns are orientation-ambiguous)",
        )
        _require(self.square_size_mm > 0, "calibration.square_size_mm must be positive")
        _require(self.min_captures >= 5, "calibration.min_captures must be >= 5")


@dataclass(frozen=True)
class PoseConfig:
    min_distance_m: float = 0.10
    max_distance_m: float = 6.0
    max_reprojection_error_px: float = 3.0

    def validate(self) -> None:
        _check_types(self, "pose")
        _require(self.min_distance_m >= 0, "pose.min_distance_m must be >= 0")
        _require(self.max_distance_m > self.min_distance_m, "pose.max_distance_m must exceed min_distance_m")
        _require(self.max_reprojection_error_px > 0, "pose.max_reprojection_error_px must be positive")


@dataclass(frozen=True)
class NavigationConfig:
    desired_distance_m: float = 1.0
    min_safe_distance_m: float = 0.5
    angle_deadband_deg: float = 8.0
    angle_hysteresis_deg: float = 3.0
    distance_hysteresis_m: float = 0.10
    smoothing_alpha: float = 0.4
    required_valid_frames: int = 5
    max_linear_mps: float = 0.5
    max_angular_rps: float = 1.0
    linear_gain: float = 0.8
    angular_gain: float = 1.5
    max_forward_angle_deg: float = 60.0
    distance_tolerance_m: float = 0.

    def validate(self) -> None:
        _check_types(self, "navigation")
        _require(self.min_safe_distance_m > 0, "navigation.min_safe_distance_m must be positive")
        _require(
            self.desired_distance_m > self.min_safe_distance_m,
            "navigation.desired_distance_m must exceed min_safe_distance_m",
        )
        _require(self.angle_deadband_deg >= 0, "navigation.angle_deadband_deg must be >= 0")
        _require(self.angle_hysteresis_deg >= 0, "navigation.angle_hysteresis_deg must be >= 0")
        _require(self.distance_hysteresis_m >= 0, "navigation.distance_hysteresis_m must be >= 0")
        _require(0 <= self.distance_tolerance_m <= self.distance_hysteresis_m,
                 "navigation.distance_tolerance_m must be within distance hysteresis")
        _require(0 < self.smoothing_alpha <= 1, "navigation.smoothing_alpha must be in (0, 1]")
        _require(self.required_valid_frames >= 1, "navigation.required_valid_frames must be >= 1")
        _require(self.max_linear_mps > 0, "navigation.max_linear_mps must be positive")
        _require(self.max_angular_rps > 0, "navigation.max_angular_rps must be positive")
        _require(self.linear_gain > 0 and self.angular_gain > 0, "navigation gains must be positive")
        _require(
            0 < self.max_forward_angle_deg <= 90,
            "navigation.max_forward_angle_deg must be in (0, 90]",
        )
        _require(
            self.angle_deadband_deg + self.angle_hysteresis_deg < self.max_forward_angle_deg,
            "navigation.angle_deadband_deg + angle_hysteresis_deg must be below max_forward_angle_deg",
        )


@dataclass(frozen=True)
class HumanPoseConfig:
    """Phase 0.1 human-pose tracking"""

    enabled: bool = False
    backend: str = "mediapipe"
    model_path: str = "models/pose_landmarker_lite.task"
    max_people: int = 4
    min_pose_confidence: float = 0.5        
    min_landmark_visibility: float = 0.5    
    tag_mount: str = "torso"                # torso | belt | chest
    association_margin: float = 0.35        
    max_prediction_s: float = 2.0           
    max_target_speed: float = 1.5           
    reacquire_gap_cap_s: float = 0.5        
    inference_interval_s: float = 0.10      
    inference_max_side_px: int = 0          
    threaded: bool = True                   
    max_pose_age_s: float = 0.5             
    time_sync_tolerance_s: float = 0.15     
    stop_on_uncertain_person: bool = True  
    show_diagnostics: bool = True          
    adaptive_inference: bool = False
    retry_margin: float = 0.
    recovery_side_px: int = 0
    near_distance_m: float = 1.25
    near_exit_distance_m: float = 1.40
    near_margin: float = 0.
    turn_speed_threshold: float = .35
    turn_margin: float = 0.
    following_interval_s: float = .18
    holding_interval_s: float = .25
    idle_interval_s: float = .40

    @property
    def model_file(self) -> Path:
        p = Path(self.model_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def validate(self) -> None:
        _check_types(self, "human_pose")
        _require(self.backend in ("mediapipe",), "human_pose.backend must be 'mediapipe'")
        _require(bool(self.model_path.strip()), "human_pose.model_path must not be empty")
        _require(1 <= self.max_people <= 10, "human_pose.max_people must be 1..10")
        _require(0 < self.min_pose_confidence <= 1, "human_pose.min_pose_confidence must be in (0, 1]")
        _require(0 < self.min_landmark_visibility <= 1, "human_pose.min_landmark_visibility must be in (0, 1]")
        _require(self.tag_mount in ("torso", "belt", "chest"), "human_pose.tag_mount must be torso, belt or chest")
        _require(0 <= self.association_margin <= 2, "human_pose.association_margin must be in [0, 2]")
        _require(0 < self.max_prediction_s <= 30, "human_pose.max_prediction_s must be in (0, 30]")
        _require(0 < self.max_target_speed <= 10, "human_pose.max_target_speed must be in (0, 10]")
        _require(0 < self.reacquire_gap_cap_s <= 5, "human_pose.reacquire_gap_cap_s must be in (0, 5]")
        _require(0 <= self.inference_interval_s <= 5, "human_pose.inference_interval_s must be in [0, 5]")
        _require(self.inference_max_side_px == 0 or 128 <= self.inference_max_side_px <= 4096,
                 "human_pose.inference_max_side_px must be 0 or 128..4096")
        _require(0 <= self.retry_margin <= .1, "human_pose.retry_margin must be in [0, 0.1]")
        _require(self.recovery_side_px == 0 or 128 <= self.recovery_side_px <= 4096,
                 "human_pose.recovery_side_px must be 0 or 128..4096")
        _require(0 < self.near_distance_m < self.near_exit_distance_m <= 5,
                 "Invalid human_pose near-distance hysteresis")
        _require(0 < self.turn_speed_threshold <= 10, "Invalid human_pose.turn_speed_threshold")
        _require(0 <= self.turn_margin <= .1, "Invalid human_pose.turn_margin")
        _require(0 <= self.near_margin <= .1, "Invalid human_pose.near_margin")
        _require(0 < self.max_pose_age_s <= 10, "human_pose.max_pose_age_s must be in (0, 10]")
        _require(0 < self.time_sync_tolerance_s <= 2, "human_pose.time_sync_tolerance_s must be in (0, 2]")
        _require(self.max_pose_age_s >= self.inference_interval_s,
                 "human_pose.max_pose_age_s must be at least inference_interval_s")
        for field_name in ("following_interval_s", "holding_interval_s", "idle_interval_s"):
            interval = getattr(self, field_name)
            _require(0 < interval <= 1, f"human_pose.{field_name} must be in (0, 1]")
            if self.adaptive_inference:
                _require(self.inference_interval_s <= interval < self.max_pose_age_s,
                         f"human_pose.{field_name} must fit between inference interval and pose expiry")


@dataclass(frozen=True)
class TrackingConfig:
    center_deadband: float = 0.10
    center_hysteresis: float = 0.03
    turn_threshold: float = 0.35
    frame_edge_margin: float = 0.08
    pose_loss_debounce_s: float = 0.15
    reacquire_timeout_s: float = 1.0
    reacquire_max_rps: float = 0.20
    reacquire_min_confidence: float = 0.70
    reacquire_gate_scale: float = 0.35
    reacquire_shape_error: float = 0.20

    def validate(self) -> None:
        _check_types(self, "tracking")
        _require(0 < self.center_deadband < self.center_deadband + self.center_hysteresis
                 < self.turn_threshold < 1, "Invalid image centering thresholds")
        _require(0 < self.frame_edge_margin < .3, "Invalid frame edge margin")
        _require(0 <= self.pose_loss_debounce_s <= .5, "Invalid pose debounce")
        _require(0 < self.reacquire_timeout_s <= 2, "Invalid search timeout")
        _require(0 < self.reacquire_max_rps <= .3, "Invalid search angular cap")
        _require(0.7 <= self.reacquire_min_confidence <= 1, "Invalid search confidence")
        _require(0 < self.reacquire_gate_scale <= .5, "Invalid search displacement gate")
        _require(0 < self.reacquire_shape_error <= .5, "Invalid search shape gate")


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tag: TagConfig = field(default_factory=TagConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    human_pose: HumanPoseConfig = field(default_factory=HumanPoseConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def validate(self) -> None:
        for section in (self.camera, self.tag, self.calibration, self.pose, self.navigation, self.human_pose, self.tracking):
            section.validate()
        _require(
            self.navigation.desired_distance_m <= self.pose.max_distance_m,
            "navigation.desired_distance_m must not exceed pose.max_distance_m",
        )


def _build_section(cls: type, data: Optional[Mapping[str, Any]], name: str):
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"Section '{name}' must be a mapping")
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{name}': {sorted(unknown)}")
    return cls(**data)


def config_from_dict(data: Optional[Mapping[str, Any]]) -> AppConfig:
    """Build and validate an AppConfig from a plain mapping (e.g. parsed YAML)."""
    data = data or {}
    if not isinstance(data, Mapping):
        raise ConfigError("Top level of the config must be a mapping")
    sections = {f.name: f.default_factory for f in fields(AppConfig)}
    unknown = set(data) - set(sections)
    if unknown:
        raise ConfigError(f"Unknown config section(s): {sorted(unknown)}")
    cfg = AppConfig(
        camera=_build_section(CameraConfig, data.get("camera"), "camera"),
        tag=_build_section(TagConfig, data.get("tag"), "tag"),
        calibration=_build_section(CalibrationConfig, data.get("calibration"), "calibration"),
        pose=_build_section(PoseConfig, data.get("pose"), "pose"),
        navigation=_build_section(NavigationConfig, data.get("navigation"), "navigation"),
        human_pose=_build_section(HumanPoseConfig, data.get("human_pose"), "human_pose"),
        tracking=_build_section(TrackingConfig, data.get("tracking"), "tracking"),
    )
    cfg.validate()
    return cfg


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load configuration from YAML (default: config/trac_config.yaml)."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML: {exc}") from exc
    return config_from_dict(data)


def with_overrides(cfg: AppConfig, *, camera_index: Optional[int] = None,
                   assigned_id: Optional[int] = None,
                   tag_size_mm: Optional[float] = None,
                   pose_enabled: Optional[bool] = None,
                   pose_model: Optional[str] = None,
                   pose_diagnostics: Optional[bool] = None) -> AppConfig:
    """Return a validated copy of cfg with command-line overrides applied."""
    camera, tag, human_pose = cfg.camera, cfg.tag, cfg.human_pose
    if pose_enabled is not None:
        human_pose = dataclasses.replace(human_pose, enabled=pose_enabled)
    if pose_model is not None:
        human_pose = dataclasses.replace(human_pose, model_path=pose_model)
    if pose_diagnostics is not None:
        human_pose = dataclasses.replace(human_pose, show_diagnostics=pose_diagnostics)
    if camera_index is not None:
        camera = dataclasses.replace(camera, index=camera_index)
    if assigned_id is not None:
        tag = dataclasses.replace(tag, assigned_id=assigned_id)
    if tag_size_mm is not None:
        tag = dataclasses.replace(tag, size_mm=tag_size_mm)
    new_cfg = dataclasses.replace(cfg, camera=camera, tag=tag, human_pose=human_pose)
    new_cfg.validate()
    return new_cfg
