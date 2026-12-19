"""Only named local factories may be loaded from configuration."""
from pathlib import Path
import json
import yaml
from .contracts import TrackingObservation, VoiceIntent, ObstacleObservation, number
from .workers.tracking_adapter import TrackingAdapter
from .workers.voice_adapter import VoiceAdapter
from .workers.lidar_adapter import LidarAdapter
from .actuators.webots import Webots
from .actuators.simulated import Simulated

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config/supervisor.json"
WORKERS = {"phase0_tracking": ("tracking", TrackingAdapter, TrackingObservation),
           "phase1_voice": ("voice", VoiceAdapter, VoiceIntent),
           "simulated_lidar": ("lidar", LidarAdapter, ObstacleObservation)}
ACTUATORS = {"webots": Webots, "simulated": Simulated}


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.update(yaml.safe_load(path.with_name("workers.yaml").read_text(encoding="utf-8")))
    if cfg["input"] == "webcam" and cfg["actuator"] == "webots":
        cfg["actuator"] = "simulated"
    for key in ("phase0_root", "phase1_root"):
        cfg[key] = (path.parent.parent / cfg[key]).resolve()
    if (cfg["input"] not in ("webots", "webcam") or cfg["host"] != "127.0.0.1"
            or cfg["actuator"] not in ACTUATORS):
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
    return cfg


def build(cfg, frames):
    workers, types = {}, {}
    for name, spec in cfg["workers"].items():
        role, factory, payload = WORKERS[spec["adapter"]]
        if role != name or type(spec["enabled"]) is not bool:
            raise ValueError(f"Invalid worker configuration for {name}")
        if spec["enabled"]:
            workers[name] = factory(cfg, frames)
            types[name] = payload
    required = {"tracking", "voice"}
    if cfg["lidar"]["required"]:
        required.add("lidar")
    if not required <= workers.keys():
        raise ValueError("A required worker is disabled or missing")
    if cfg["actuator"] == "simulated" and cfg["input"] == "webots":
        raise ValueError("Webots frames require the Webots bridge")
    return workers, types, ACTUATORS[cfg["actuator"]](cfg, frames)
