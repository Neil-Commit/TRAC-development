"""Compare pose and detector diagnostics on the same saved camera frames."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from trac_phase3.registry import load_config
from trac_phase3.vision.backend import PersonDetector
from trac_phase3.vision.person_diagnostics import Association, STABLE_FRAMES
from trac_phase3.workers.tracking_adapter import build_pipeline, normalize


def compare(paths, detector, writer):
    cfg = load_config(profile="webots")
    phase0, pipeline, _ = build_pipeline(cfg, single_frame=True)
    association = Association()
    stats = []
    try:
        for index, path in enumerate(paths, 1):
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable image: {path}")
            if path.stem.startswith("range_"):
                association = Association()
                pipeline.process_no_frame()
            stamp = 10. + index * .2
            start = perf_counter()
            result = pipeline.process(frame, stamp)
            baseline = normalize(result, stamp, phase0.human_pose.max_pose_age_s, cfg["tag_id"])
            baseline_ms = (perf_counter() - start) * 1000
            tags = tuple(tuple(map(float, tag.center)) for tag in result.detections if tag.tag_id == cfg["tag_id"])
            start = perf_counter()
            regions = detector.detect(frame)
            status, progress = association.update(regions, tags, index, stamp)
            detector_ms = (perf_counter() - start) * 1000
            row = (path.stem, len(tags), baseline.person_verified, len(regions), status, progress,
                   round(baseline_ms, 3), round(detector_ms, 3))
            stats.append(row)
            writer.writerow(row)
    finally:
        pipeline.close()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--person-detector-model", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    route = sorted(args.captures.glob("route_*.png"))
    ranges = sorted(args.captures.glob("range_*.png"))
    if not route and not ranges:
        parser.error("Expected route_*.png or range_*.png images")
    with args.csv.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("capture", "assigned_tags", "pose_verified", "regions", "candidate_status",
                         "candidate_stable_frames", "pose_pipeline_ms", "candidate_pass_ms"))
        results = compare(route + ranges, PersonDetector(args.person_detector_model), writer)
    for label, rows in (("Route", results[:len(route)]), ("Ranges", results[len(route):])):
        if not rows:
            continue
        print(f"{label}: {len(rows)} frames, {sum(row[1] > 0 for row in rows)} with tag, "
              f"{sum(row[2] for row in rows)} pose verified, {sum(row[3] > 0 for row in rows)} with regions, "
              f"{sum(row[5] > 0 for row in rows)} unique matches, "
              f"{sum(row[5] == STABLE_FRAMES for row in rows)} stable matches.")
        for name, column in (("Pose pipeline", 6), ("Detector pass using the same tag result", 7)):
            ms = [row[column] for row in rows]
            print(f"  {name} median/p95: {np.median(ms):.1f}/{np.percentile(ms, 95):.1f} ms")
    for row in results[len(route):]:
        print(row[0], f"pose verified={row[2]}; {row[3]} regions; {row[4]}")


if __name__ == "__main__":
    main()
