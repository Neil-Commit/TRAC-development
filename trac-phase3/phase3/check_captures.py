"""Compare Webots BGRA buffers against the native PNG for each stationary trial."""
from pathlib import Path
import sys
from time import monotonic
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from trac_phase3.geometry import bgra_to_bgr
from trac_phase3.registry import load_config
from trac_phase3.workers.tracking_adapter import build_pipeline, normalize


def main():
    cfg = load_config()
    files = sorted((ROOT / "docs/captures").glob("h*_d*.png"))
    if len(files) != 12:
        raise RuntimeError("Expected twelve rendered trials")
    w, h = cfg["camera_width"], cfg["camera_height"]
    for path in files:
        frame = bgra_to_bgr(path.with_suffix(".bgra").read_bytes(), w, h)
        if not np.array_equal(frame, cv2.imread(str(path))):
            raise RuntimeError(f"Conversion mismatch {path.name}")
        c, pipeline, _ = build_pipeline(cfg, single_frame=True)
        try:
            result = pipeline.process(frame, monotonic())
            obs = normalize(result, monotonic(), c.human_pose.max_pose_age_s, cfg["tag_id"])
            print(path.stem, obs.tag_id, round(obs.distance_m or 0, 3), obs.status,
                  result.target.num_people, result.pose_stats.last_error, flush=True)
        finally:
            pipeline.close()


if __name__ == "__main__":
    main()
