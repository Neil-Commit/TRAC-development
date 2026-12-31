"""Replay Webots images through the Pi process, camera queue and supervisor. No hardware I/O."""
import argparse
from collections import Counter
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

import cv2
from drive_trial import ROOT, SupervisorRuntime, factory, load_config
from trac_phase3.cameras.base import Frame
from trac_phase3.cameras.picamera2 import PiCamera
from trac_phase3.cameras.webots import calibration
from trac_phase3.contracts import State
from trac_phase3.workers.tracking_adapter import TrackingAdapter


PRESETS = {"economy": "imx708-wide-480p", "balanced": "imx708-wide-540p", "detail": "imx708-wide-720p"}
SCENES = ("range_1.3", "route_023", "range_1.0", "range_2.0", "route_012", "turns")


class ReplayCamera(PiCamera):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.scene = cfg["scene"]
        self.folder = cfg["images"]

    def start_device(self):
        self.images = [cv2.imread(str(self.folder / (name + ".png"))) for name in SCENES[:-1]]
        self.turns = [cv2.imread(str(path)) for path in sorted((self.folder / "turns").glob("s*_d1.3_*.png"))]
        if len(self.turns) != 66 or any(img is None or img.shape[:2] != self.size[::-1]
                                       for img in self.images + self.turns):
            raise RuntimeError("Missing or wrong-size Webots inputs")
        self.index = 0

    def capture(self, seq):
        sleep(1. / self.fps)
        index = self.scene.value
        if index == len(self.images):
            image = self.turns[self.index % len(self.turns)]
            self.index += 1
        else:
            image = self.images[index]
        return Frame(image.copy(), seq, monotonic(), self.calibration)


class ReplayTracking(TrackingAdapter):
    def run(self):
        with patch("trac_phase3.cameras.picamera2.PiCamera", ReplayCamera):
            super().run()


def replay_workers(cfg, frames):
    workers, types, output = factory(cfg, frames)
    workers["tracking"].factory = ReplayTracking
    return workers, types, output


def quality(scene, frames, visible, stable):
    if not frames:
        return False
    if scene == "route_012":
        return visible == stable == 0
    if scene == "turns":
        return visible > 0 and stable / visible >= .75
    return visible / frames >= .95 and stable / frames >= .90


def exercise(cfg):
    runtime = SupervisorRuntime(cfg, replay_workers)
    voice = runtime.workers["voice"]

    def wait(label, predicate, timeout=8):
        end = monotonic() + timeout
        while monotonic() < end:
            snap = runtime.snapshot
            if snap:
                for worker in snap[1].values():
                    if worker.state == State.FAULT:
                        raise RuntimeError(worker.error)
                if "tracking" in snap[2]:
                    obs = snap[2]["tracking"].payload
                    if predicate(snap[0], obs):
                        print("PASS", label, snap[0].reason, flush=True)
                        return snap[0]
            sleep(.02)
        raise AssertionError((label, runtime.snapshot))

    runtime.start()
    try:
        wait("stable wearer", lambda d,p: p.stable_tag_pose and d.blocking_sources == ("stop",)
             and monotonic() > runtime.engine.state.rearm_after, 25)
        voice.say("follow")
        d = wait("simulated advance", lambda d,p: d.forward_mps > 0)
        assert d.last_observed_position.x_m is None
        cfg["scene"].value = 1
        d = wait("loss wait", lambda d,p: d.recovery == "search_wait")
        deadline = d.scan_not_before
        while monotonic() < deadline:
            assert not runtime.snapshot[0].motion_authorized
            sleep(.015)
        d = wait("stationary without odometry", lambda d,p: d.recovery == "search_hold")
        assert not d.motion_authorized and d.recovery_progress.cause == "NO_LOCALIZATION"
        cfg["scene"].value = 0
        wait("reacquire disarmed", lambda d,p: p.stable_tag_pose and not d.motion_authorized
             and monotonic() > runtime.engine.state.rearm_after)
        voice.say("follow")
        wait("fresh FOLLOW", lambda d,p: d.forward_mps > 0)
        voice.say("stop")
        wait("STOP", lambda d,p: not runtime.engine.state.follow and not d.motion_authorized)
        failures = []
        for scene in (2,3,4,5):
            cfg["scene"].value = scene
            changed = monotonic()
            sleep(.25)
            seen = set()
            visible = verified = poses = 0
            last_valid = monotonic()
            worst = 0.
            first = None
            misses = 0
            reasons = Counter()
            end = monotonic() + (5. if scene in (2,5) else 2.)
            while monotonic() < end:
                d, health, samples = runtime.snapshot[:3]
                p = samples["tracking"].payload
                assert not d.motion_authorized and health["tracking"].state == State.HEALTHY
                stamp = samples["tracking"].timestamp_monotonic
                if stamp >= changed and p.frame_seq not in seen:
                    seen.add(p.frame_seq)
                    visible += int(p.tag_visible)
                    fresh = p.stable_tag_pose and p.tag_visible and p.pose_expires > monotonic()
                    verified += int(fresh)
                    poses += int(p.person_visible)
                    misses += p.frame_gap
                    if not fresh:
                        reasons[p.status if not p.person_verified else p.tracking_state] += 1
                    if fresh:
                        last_valid = monotonic()
                        if first is None:
                            first = round((last_valid-changed)*1000)
                worst = max(worst, monotonic()-last_valid)
                sleep(.02)
            assert seen
            print("OBS", SCENES[scene], "frames", len(seen), "visible", visible,
                  "pose", poses, "stable", verified, flush=True)
            passed = quality(SCENES[scene], len(seen), visible, verified)
            if not passed:
                failures.append(SCENES[scene])
            print("QUALITY", SCENES[scene], "PASS" if passed else "FAIL",
                  "first_ms", first, "unstable_ms", round(worst*1000), "skipped", misses,
                  "unverified", dict(reasons), flush=True)
            if scene == 4:
                assert not visible and not verified
            else:
                assert visible
        return failures
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("webots", type=Path)
    parser.add_argument("--pi-preset", choices=PRESETS, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1,11), default=1)
    parser.add_argument("--require-quality", action="store_true")
    args = parser.parse_args()
    cfg = load_config(profile="pi-sensors", pi_preset=args.pi_preset)
    camera = load_config(profile="webots", camera_profile=PRESETS[args.pi_preset])
    sys.path.insert(0, str(cfg["phase0_root"] / "src"))
    from trac.calibration import CameraCalibration, save_calibration
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "turns").mkdir()
        env = dict(os.environ, TRAC_CAMERA_PROFILE=camera["camera_profile"], TRAC_RGB_EVAL_DIR=tmp,
                   TRAC_RENDER_TRIAL="0", TRAC_DRIVE_TRIAL="0")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        subprocess.run([str(args.webots), "--batch", "--minimize", "--mode=fast", "--stdout", "--stderr",
                        str(ROOT / "webots/worlds/trac_cabinet.wbt")], env=env, check=True, timeout=150)
        cal = calibration(camera, CameraCalibration)
        cal.pattern["lens_position"] = cfg["lens_position"]
        cfg.update(pi_calibration=directory/"mock.json", images=directory, scene=get_context("spawn").Value("i", 0))
        save_calibration(cfg["pi_calibration"], cal)
        failures = []
        for run in range(args.rounds):
            print("REPLAY", args.pi_preset, run+1, flush=True)
            cfg["scene"].value = 0
            failures.extend(exercise(cfg))
        if args.require_quality and failures:
            raise SystemExit("Tracking quality below target: " + ", ".join(failures))


if __name__ == "__main__":
    main()
