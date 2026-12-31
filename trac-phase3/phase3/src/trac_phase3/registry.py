"""Only named local factories may be loaded from configuration."""
from pathlib import Path
import json
import yaml
from .compartment_controller import validate_config
from .contracts import TrackingObservation, VoiceIntent, ObstacleObservation, number
from .workers.tracking_adapter import TrackingAdapter
from .workers.voice_adapter import VoiceAdapter
from .workers.lidar_adapter import LidarAdapter
from .actuators.simulated import Simulated
from .tag_recovery import SWEEP_BRAKING_MARGIN_DEG

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/supervisor.json"
WORKERS = {"phase0_tracking": ("tracking", TrackingAdapter, TrackingObservation),
           "phase1_voice": ("voice", VoiceAdapter, VoiceIntent),
           "simulated_lidar": ("lidar", LidarAdapter, ObstacleObservation)}
PROFILES = ("laptop", "webots", "pi-sensors", "pi-uart")
PI_PRESETS = ("economy", "balanced", "detail")


def configure_pi(cfg, path, preset=None):
    settings = json.loads(path.with_name("pi-tracking.json").read_text(encoding="utf-8"))
    name = preset or cfg["pi_preset"]
    if name not in PI_PRESETS:
        raise ValueError("Unknown Pi preset")
    w, h, side, interval, recovery, margin = settings["presets"][name]
    pose = dict(settings["pose_settings"], inference_interval_s=interval, inference_max_side_px=side,
                recovery_side_px=recovery, retry_margin=margin)
    cfg.update(pi_preset=name, camera_width=w, camera_height=h, pose_settings=pose,
               pi_calibration=cfg["pi_calibration"].format(width=w, height=h),
               tag_recovery=settings["tag_recovery"])


def validate_profile(cfg):
    source, output = cfg["input"], cfg["actuator"]
    if source not in ("webots", "webcam", "picamera2") or output not in ("webots", "simulated", "uart"):
        raise ValueError("Unknown camera or output")
    if cfg["execution"] not in ("thread", "process") or cfg["audio"] != "microphone":
        raise ValueError("Unknown worker mode or audio source")
    if source == "webots" and (output != "webots" or cfg["execution"] != "thread"):
        raise ValueError("Webots frames require the local threaded Webots bridge")
    if output == "webots" and cfg["port"] == 65535:
        raise ValueError("Webots needs port and port+1")
    if output == "uart" and (cfg["profile"] != "pi-uart" or source != "picamera2"):
        raise ValueError("UART requires the explicit pi-uart profile")
    if cfg["profile"].startswith("pi-") or source == "picamera2":
        if (source != "picamera2" or output == "webots" or cfg["execution"] != "process"
                or cfg["strict_rearm"] is not True or cfg["access"] != "disabled"
                or cfg["workers"]["lidar"]["enabled"]):
            raise ValueError("Invalid Pi profile")
        if not isinstance(cfg.get("tag_recovery"), dict):
            raise ValueError("Missing Pi recovery policy")
        if not number(cfg["lens_position"]) or cfg["lens_position"] < 0:
            raise ValueError("Invalid focus setting")
        if not number(cfg["camera_fps"]) or not 1 <= cfg["camera_fps"] <= 60:
            raise ValueError("Invalid camera rate")
    if cfg.get("profile") == "pi-uart" and output != "uart":
        raise ValueError("Expected UART for bench profile")
    if not number(cfg["audio_max_age_s"]) or not 0 < cfg["audio_max_age_s"] <= cfg["voice_ttl_s"]:
        raise ValueError("Invalid audio age")
    if type(cfg.get("resume_after_data_gap",False)) is not bool:
        raise ValueError("Invalid data recovery option")
    if type(cfg.get("allow_pose_search", True)) is not bool:
        raise ValueError("Invalid pose search option")
    recovery = cfg.get("tag_recovery")
    if recovery is not None:
        limits = dict(center_rate_rps=.3, search_rate_rps=.3, sweep_degrees=45,
                      max_degrees=180, timeout_s=30, wait_s=10., camera_forward_m=.6,
                      last_seen_s=1., min_range_m=2., pause_s=.50, pause_total_s=.75,
                      pause_limit=2, resume_frames=10, pause_yaw_deg=3., pause_drift_m=.03)
        pi = cfg["profile"] in ("pi-sensors", "pi-uart")
        if pi:
            limits.update(center_rate_rps=.15, search_rate_rps=.15, wait_s=3., sweep_degrees=40, timeout_s=28.)
            if isinstance(recovery, dict) and "camera_forward_m" in recovery and recovery["camera_forward_m"] is None:
                recovery = {k: v for k,v in recovery.items() if k != "camera_forward_m"}
                del limits["camera_forward_m"]
            if not isinstance(recovery, dict) or cfg.get("allow_pose_search", True) or recovery.get("wait_s") != 3.:
                raise ValueError("Invalid Pi search policy")
        if (not pi and (cfg["profile"] != "webots" or source != "webots" or output != "webots")
                or not isinstance(recovery, dict) or set(recovery) != set(limits)
                or any(not number(recovery[key]) or not 0 < recovery[key] <= limit
                       for key, limit in limits.items())
                or recovery["max_degrees"] < 4 * recovery["sweep_degrees"] + SWEEP_BRAKING_MARGIN_DEG
                or recovery["min_range_m"] < .5 or recovery["pause_total_s"] < recovery["pause_s"]
                or type(recovery["pause_limit"]) is not int or type(recovery["resume_frames"]) is not int
                or recovery["resume_frames"] < 3):
            raise ValueError("Invalid tag recovery settings")
    if cfg.get("resume_after_data_gap") and (output!="webots" or cfg["profile"] not in ("webots","legacy")):
        raise ValueError("Automatic data recovery is limited to Webots")
    if cfg["execution"] == "process":
        cfg["preview"] = False



def load_config(path=DEFAULT_CONFIG, profile=None, camera_profile=None, pi_preset=None):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.update(yaml.safe_load(path.with_name("workers.yaml").read_text(encoding="utf-8")))
    if profile is not None:
        if profile not in PROFILES:
            raise ValueError("Unknown deployment profile")
        cfg.update(json.loads(path.with_name(profile + ".json").read_text(encoding="utf-8")))
    elif cfg["input"] == "webcam" and cfg["actuator"] == "webots":
        cfg["actuator"] = "simulated"
    cfg["profile"] = profile or "legacy"
    if profile in ("pi-sensors", "pi-uart"):
        configure_pi(cfg, path, pi_preset)
    elif pi_preset is not None:
        raise ValueError("Pi presets require a Pi profile")
    if profile == "webots":
        import os
        from .cameras.webots import configure_camera
        from .geometry import validate_geometry
        validate_geometry(cfg)
        cfg["tag_recovery"]["camera_forward_m"] = cfg["cabinet_geometry"]["camera_forward_m"]
        selected = camera_profile or os.environ.get("TRAC_CAMERA_PROFILE", cfg.get("camera_profile"))
        if selected == "imx708-wide-native":
            raise ValueError("Native resolution is for offline Webots captures only")
        if selected:
            configure_camera(cfg, selected)
        elif (cfg["camera_width"], cfg["camera_height"], cfg["camera_fov_rad"]) == (1280, 720, 1.4):
            configure_camera(cfg, "webots-default")
    elif camera_profile is not None:
        raise ValueError("Camera presets require --profile webots")
    for key, default in dict(execution="thread", preview=True, strict_rearm=False,
                             audio="microphone", access="position", audio_max_age_s=.6).items():
        cfg.setdefault(key, default)
    if "pi_calibration" in cfg:
        cfg["pi_calibration"] = (path.parent.parent / cfg["pi_calibration"]).resolve()
    validate_profile(cfg)
    for key in ("phase0_root", "phase1_root"):
        cfg[key] = (path.parent.parent / cfg[key]).resolve()
    if cfg["actuator"] == "webots" and cfg["host"] != "127.0.0.1":
        raise ValueError("Invalid local input or actuator")
    for key, limit in (("port", 65535), ("camera_width", 4096), ("camera_height", 4096), ("tag_id", 586)):
        if type(cfg[key]) is not int or not (0 if key == "tag_id" else 1) <= cfg[key] <= limit:
            raise ValueError(key)
    lidar = cfg["lidar"]
    for n in (cfg["camera_fov_rad"], cfg["tracking_ttl_s"], cfg["voice_ttl_s"], cfg["tag_size_m"],
              cfg["desired_distance_m"], lidar["stale_after_s"], lidar["stop_distance_m"]):
        if not number(n) or n <= 0:
            raise ValueError("Invalid camera, distance or timeout setting")
    if cfg["camera_fov_rad"] >= 3.14159265 or type(lidar["required"]) is not bool:
        raise ValueError("Invalid FOV or LiDAR requirement")
    if cfg["access"] == "position":
        validate_config(cfg["compartments"])
    elif cfg["access"] != "disabled":
        raise ValueError("Invalid compartment mode")
    return cfg


def build(cfg, frames):
    validate_profile(cfg)
    workers, types = {}, {}
    for name, spec in cfg["workers"].items():
        role, factory, payload = WORKERS[spec["adapter"]]
        if role != name or type(spec["enabled"]) is not bool:
            raise ValueError(f"Invalid worker configuration for {name}")
        if spec["enabled"]:
            if cfg["execution"] == "process" and name in ("voice", "tracking"):
                from .process_worker import ProcessWorker
                workers[name] = ProcessWorker(name, factory, cfg)
            else:
                workers[name] = factory(cfg, frames)
            types[name] = payload
    required = {"tracking", "voice"}
    if cfg["lidar"]["required"]:
        required.add("lidar")
    if not required <= workers.keys():
        raise ValueError("A required worker is disabled or missing")
    if cfg["actuator"] == "webots":
        from .actuators.webots import Webots
        output = Webots(cfg, frames)
    elif cfg["actuator"] == "uart":
        from .actuators.uart import UART
        output = UART(cfg)
    else:
        output = Simulated(cfg, frames)
    return workers, types, output
