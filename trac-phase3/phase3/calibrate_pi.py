"""Headless chessboard calibration using the same camera mode as the Pi profiles."""
from pathlib import Path
import argparse
import sys
from time import monotonic
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trac_phase3.registry import PI_PRESETS, load_config
from trac_phase3.cameras.picamera2 import PiCamera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--pi-preset", choices=PI_PRESETS)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--square-mm", type=float, required=True)
    args = parser.parse_args()
    if min(args.cols, args.rows) < 3 or not 0 < args.square_mm < 1000:
        parser.error("Check board dimensions")
    cfg = load_config(profile="pi-sensors", pi_preset=args.pi_preset)
    path = cfg["pi_calibration"]
    if path.exists():
        parser.error("Choose a new calibration file or move the old one first")
    sys.path.insert(0, str(cfg["phase0_root"] / "src"))
    from trac.calibration import (chessboard_object_points, calibrate_from_points,
                                  calibration_problem, save_calibration)
    camera = PiCamera(cfg)
    points = []
    camera.open()
    try:
        while len(points) < 18:
            input(f"View {len(points)+1}/18. Move and tilt the board, hold still and press Enter. ")
            start = monotonic()
            while monotonic() < start + 5:
                sample = camera.read_latest(.5)
                if sample and sample.captured > start:
                    break
            else:
                raise RuntimeError("No fresh camera image")
            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCornersSB(gray, (args.cols, args.rows))
            if ok:
                points.append(corners)
            else:
                print("Board not found. Retry this view.")
    finally:
        camera.close()
    obj = chessboard_object_points(args.cols, args.rows, args.square_mm / 1000)
    result = calibrate_from_points([obj]*len(points), points, camera.size,
                                   dict(vars(args), lens_position=cfg["lens_position"]))
    error = calibration_problem(result, camera.size, 1.5)
    if error:
        raise ValueError(error)
    save_calibration(path, result)
    print(path, "RMS pixels", result.rms_error_px)


if __name__ == "__main__":
    main()
