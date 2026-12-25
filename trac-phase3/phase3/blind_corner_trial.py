"""Verify LOP waiting and rotation-only recovery at mirrored rendered blind corners."""
import argparse
from math import degrees, hypot, pi, remainder
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from drive_trial import ROOT, SupervisorRuntime, factory, load_config
from speech_fixture import SpeechFixture


def exercise(runtime, set_scene, truth, side, follow):
    def wait(description, predicate, timeout=12):
        end = monotonic() + timeout
        while monotonic() < end:
            snapshot = runtime.snapshot
            if snapshot and predicate(snapshot):
                return snapshot
            sleep(.015)
        raise AssertionError(f"{side} {description}: {runtime.snapshot}")

    sign = 1 if side == "left" else -1
    wait("verified before FOLLOW", lambda s: s[0].blocking_sources == ("stop",), 18)
    runtime.workers["voice"].emit(follow)
    wait("verified LOP and following", lambda s: s[0].last_observed_position is not None and s[0].forward_mps > .1)
    set_scene(f"blind_walk_{side}")
    start = wait("fresh loss", lambda s: s[0].recovery == "search_wait")[0]
    lop = start.last_observed_position
    deadline = start.scan_not_before
    assert lop is not None and deadline is not None
    origin = runtime.feedback.position_xy
    last_yaw = runtime.feedback.yaw_rad
    travel, wait_polls = 0., 0
    scanning = False

    def measure(s):
        nonlocal travel, last_yaw, wait_polls, lop, deadline, origin, scanning
        d = s[0]
        if d.recovery_progress and d.recovery_progress.outcome in ("cancelled", "exhausted"):
            raise AssertionError(f"{side} recovery stopped: {d.recovery_progress}")
        if d.recovery == "search_paused":
            assert not d.motion_authorized and d.forward_mps == d.turn_rps == 0.
        if not scanning and d.scan_not_before != deadline:
            if d.recovery != "search_wait":
                return d
            deadline, lop = d.scan_not_before, d.last_observed_position
            origin = runtime.feedback.position_xy
            last_yaw = runtime.feedback.yaw_rad
            travel, wait_polls = 0., 0
        if d.recovery == "search":
            scanning = True
        if scanning:
            assert not s[2]["tracking"].payload.tag_visible, "Tag appeared through the blind corner"
        assert d.forward_mps == 0., "Positive or negative translation while the tag was hidden"
        assert d.last_observed_position == lop, "LOP changed while the tag was hidden"
        if d.recovery == "search_wait":
            assert d.turn_rps == 0
            wait_polls += 1
        yaw = runtime.feedback.yaw_rad
        travel += abs(remainder(yaw - last_yaw, 2 * pi))
        last_yaw = yaw
        return d

    first = wait("first scan leg", lambda s: measure(s).recovery == "search", 10)
    start_heading = runtime.engine.tag_recovery.start_heading
    assert wait_polls > 50 and monotonic() >= deadline
    assert first[0].turn_rps * sign > 0, (side, lop, first[0].reason)
    wait("opposite scan leg", lambda s: measure(s).turn_rps * sign < 0, 10)
    returning = wait("return to original heading", lambda s: measure(s).recovery == "search_return", 15)
    assert returning[0].turn_rps * sign > 0
    done = wait("bounded scan ends", lambda s: measure(s).recovery == "search_hold", 24)
    assert not done[0].motion_authorized and done[0].recovery_progress.outcome == "complete"
    sleep(.3)
    measure(runtime.snapshot)
    body_travel = hypot(*(a - b for a, b in zip(origin, runtime.feedback.position_xy)))
    heading_error = abs(degrees(remainder(runtime.feedback.yaw_rad - start_heading, 2 * pi)))
    assert 145 < degrees(travel) <= 180 and body_travel < .15 and heading_error <= 1., heading_error

    rows = [list(map(float, row)) for line in truth.read_text(encoding="ascii").splitlines()
            if len(row := line.split()) == 5]
    frame_stamp, tag_x, tag_y, *_ = min(rows, key=lambda row: abs(row[0] - lop.captured))
    error = hypot(lop.x_m - tag_x, lop.y_m - tag_y)
    assert abs(frame_stamp - lop.captured) < .001 and error < .25, (lop, tag_x, tag_y, error)
    wait_rows = [row for row in rows if deadline - 2.7 <= row[0] < deadline]
    assert len(wait_rows) > 15 and all(left == right == 0. for _, _, _, left, right in wait_rows)
    assert all(abs(left + right) < 1e-5 for stamp, _, _, left, right in rows if stamp >= deadline)
    _, entries = runtime.read()
    messages = [line[10:] for source, line in entries if source == "recovery"]
    expected = [f"LOP locked at X {lop.x_m:.2f}, Y {lop.y_m:.2f} m · hold 3.0 s",
                f"LOP scan {side} · in place",
                f"LOP scan reversed {'right' if side == 'left' else 'left'} · in place",
                "LOP scan returning to original heading",
                "Returned to scan start; holding for verified target"]
    for message in expected:
        assert message in messages, messages
        messages = messages[messages.index(message)+1:]
    print(f"PASS {side}: LOP error {error:.3f} m, 3.0 s zero-wheel hold, {degrees(travel):.1f}° sweep, "
          f"{heading_error:.2f}° error after return, {body_travel:.3f} m chassis drift, no forward command", flush=True)


def run(webots, side, port, follow):
    runtime = SupervisorRuntime(dict(load_config(profile="webots"), port=port, preview=False), factory)
    with TemporaryDirectory() as temp:
        scene = Path(temp) / "scene.txt"

        def set_scene(mode):
            scene.write_text(f"- live visible {mode}", encoding="ascii")

        set_scene(f"blind_ready_{side}")
        env = dict(os.environ, TRAC_DRIVE_TRIAL="1", TRAC_TRIAL_PORT=str(port), TRAC_CABINET_TRIAL="1",
                   TRAC_MECHANIC_TRIAL_FILE=str(scene), TRAC_RENDER_TRIAL="0")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        runtime.start()
        process = None
        try:
            process = subprocess.Popen([webots, "--batch", "--minimize", "--mode=realtime",
                                        "--stdout", "--stderr", str(ROOT / "webots/worlds/trac_cabinet.wbt")],
                                       env=env)
            exercise(runtime, set_scene, scene.with_suffix(".truth"), side, follow)
        finally:
            runtime.close()
            if process and process.wait(timeout=15):
                raise AssertionError("Webots failed its disconnect check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("webots")
    parser.add_argument("--side", choices=("left", "right", "both"), default="both")
    args = parser.parse_args()
    os.environ["TRAC_MOTION_TRACE"] = "1"
    follow = SpeechFixture(("follow",)).recognize("follow")
    for side in ("left", "right"):
        if args.side in (side, "both"):
            run(args.webots, side, 18882 if side == "left" else 18884, follow)


if __name__ == "__main__":
    main()
