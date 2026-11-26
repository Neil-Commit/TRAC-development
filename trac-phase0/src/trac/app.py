"""
Keys:  q / Esc = quit   r = reset navigation filters   h = toggle HUD
       d = toggle pose diagnostics (Phase 0.1)   w = flag "wrong person" in the evaluation log (Phase 0.1)

Phase 0 (tag only):       python -m trac.app
Phase 0.1 (tag + pose):   python -m trac.app --pose
"""
#===============================================================================

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence
import numpy as np
from .calibration import try_load_calibration
from .camera import CameraError, FrameSource, WebcamSource
from .config import DEFAULT_CONFIG_PATH, ConfigError, load_config, with_overrides
from .eval_log import EvalLogger
from .human_pose import PoseBackendUnavailable, build_pose_source
from .output import CommandSink, SimulatedCommandSink
from .perf import PerfTracker
from .pipeline import FrameResult, TracPipeline

WINDOW = "TRAC Phase 0 - AprilTite navigation"
MAX_CONSECUTIVE_READ_FAILURES = 60


def run_loop(source: FrameSource, pipeline: TracPipeline, sink: CommandSink,
             show: Optional[Callable[[Optional[np.ndarray], FrameResult], int]] = None,
             max_frames: Optional[int] = None, *, perf: Optional[PerfTracker] = None,
             eval_logger: Optional[EvalLogger] = None, clock: Callable[[], float] = time.monotonic) -> int:
    """Core loop. ``perf`` and ``eval_logger`` are optional Phase 0.1 instrumentation (off by default)."""
    failures = 0
    frames = 0
    while max_frames is None or frames < max_frames:
        frame = source.read()
        if frame is None:
            failures += 1
            result = pipeline.process_no_frame() 
            if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                sink.send(result.decision)
                print("Camera stopped delivering frames; exiting.", file=sys.stderr)
                return 1
        else:
            failures = 0
            now = clock()
            if perf is not None:
                perf.camera.tick(now)
            result = pipeline.process(frame, now)
            if perf is not None:
                perf.process_ms = (clock() - now) * 1000.0
        sink.send(result.decision)
        frames += 1
        if perf is not None:
            perf.processing.tick(clock())
        if eval_logger is not None:
            stale = pipeline.target_memory.stats.stale_pose_frames if pipeline.target_memory is not None else 0
            eval_logger.log(result, perf.snapshot(result.pose_stats, stale) if perf is not None else None)

        if show is not None:
            key = show(frame, result)
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                pipeline.reset()
            if key == ord("w") and eval_logger is not None:
                eval_logger.flag("WRONG_PERSON")
    return 0
#================================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRAC Phase 0 AprilTite navigation-decision")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="path to YAML config")
    p.add_argument("--camera", type=int, help="webcam index (overrides config)")
    p.add_argument("--tag-id", type=int, help="assigned tag ID (overrides config)")
    p.add_argument("--tag-size-mm", type=float, help="printed tag size in mm (overrides config)")
    p.add_argument("--verbose", action="store_true", help="print simulated state changes to the console")
    p.add_argument("--headless", action="store_true", help="no window (use with --max-frames, for smoke tests)")
    p.add_argument("--max-frames", type=int, help="exit after this many frames")
    # ---- Phase 0.1 (human-pose tracking). Off unless enabled here or in config/trac_config.yaml ----
    p.add_argument("--pose", action="store_true", help="enable AprilTag-assisted human-pose tracking (Phase 0.1)")
    p.add_argument("--no-pose", action="store_true", help="force tag-only Phase 0 even if the config enables pose")
    p.add_argument("--require-pose", action="store_true",
                   help="exit with an error if pose tracking cannot start (default: warn and run tag-only)")
    p.add_argument("--pose-model", type=str, help="path to the pose model file (overrides config)")
    p.add_argument("--pose-diagnostics", action="store_true", help="start with pose diagnostics shown")
    p.add_argument("--eval-log", type=Path, help="write a per-frame CSV for the Phase 0 / 0.1 comparison")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.pose and args.no_pose:
        print("Configuration error: --pose and --no-pose cannot be used together", file=sys.stderr)
        return 2
    try:
        cfg = with_overrides(load_config(args.config), camera_index=args.camera,
                             assigned_id=args.tag_id, tag_size_mm=args.tag_size_mm,
                             pose_enabled=True if args.pose else (False if args.no_pose else None),
                             pose_model=args.pose_model,
                             pose_diagnostics=True if args.pose_diagnostics else None)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    calibration, load_note = try_load_calibration(cfg.calibration.path)
    if calibration is None:
        print(f"[warn] {load_note}\n[warn] Running UNCALIBRATED: tags are shown, "
              "distance and simulated movement are disabled.")

    # Phase 0.1: an unavailable pose dependency must never break the original simulator.
    pose_source, pose_note = None, ""
    if cfg.human_pose.enabled:
        try:
            pose_source = build_pose_source(cfg.human_pose)
        except PoseBackendUnavailable as exc:
            pose_note = str(exc)
            if args.require_pose:
                print(f"Pose tracking unavailable: {pose_note}", file=sys.stderr)
                return 3
            print(f"[warn] Pose tracking unavailable: {pose_note}\n[warn] Running tag-only Phase 0.")

    try:
        source = WebcamSource(cfg.camera.index, cfg.camera.width, cfg.camera.height,
                              cfg.camera.disable_autofocus)
    except CameraError as exc:
        print(f"Camera error: {exc}", file=sys.stderr)
        if pose_source is not None:
            pose_source.close()
        return 1

    import cv2
    from . import display

    pipeline = TracPipeline(cfg, calibration, load_note, pose_source=pose_source)
    sink = SimulatedCommandSink(log=args.verbose or args.headless)
    perf = PerfTracker()
    eval_logger = EvalLogger(args.eval_log, "phase0.1" if pose_source is not None else "phase0") if args.eval_log else None
    if eval_logger is not None and eval_logger.error:
        print(f"[warn] Evaluation log disabled: {eval_logger.error}", file=sys.stderr)
        eval_logger = None
    state = {"hud": True, "shown": False, "diag": cfg.human_pose.show_diagnostics}

    def show(frame: Optional[np.ndarray], result: FrameResult) -> int:
        stale = pipeline.target_memory.stats.stale_pose_frames if pipeline.target_memory is not None else 0
        img = display.render(frame, result, cfg, state["hud"], perf.snapshot(result.pose_stats, stale), pose_note,
                             state["diag"]) if frame is not None else display.render_no_frame(cfg, result)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("h"):
            state["hud"] = not state["hud"]
        if key == ord("d"):
            state["diag"] = not state["diag"]
        if state["shown"] and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return ord("q")
        state["shown"] = True
        return key

    try:
        code = run_loop(source, pipeline, sink, None if args.headless else show, args.max_frames,
                        perf=perf, eval_logger=eval_logger)
        if args.verbose or args.headless:
            snap = perf.snapshot(pipeline_pose_stats(pipeline))
            print(f"[perf] processing {snap.processing_fps:.1f} FPS | pipeline {snap.process_ms:.1f} ms | "
                  f"pose {'on' if pose_source is not None else 'off'} inference {snap.pose_inference_ms:.1f} ms, "
                  f"{snap.pose_completed} done, {snap.pose_dropped_busy} dropped")
        return code
    except KeyboardInterrupt:
        return 0
    finally:
        pipeline.close()
        if eval_logger is not None:
            eval_logger.close()
        source.release()
        if not args.headless:        # headless OpenCV builds (typical on a Raspberry Pi) have no GUI to close
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def pipeline_pose_stats(pipeline: TracPipeline):
    src = getattr(pipeline, "_pose_source", None)
    return None if src is None else src.stats()


if __name__ == "__main__":
    raise SystemExit(main())
