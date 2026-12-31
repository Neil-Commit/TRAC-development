"""Verify visible-tag rotation, a perpendicular path and wall occlusion in Webots."""
import argparse
from math import degrees, pi, remainder
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from drive_trial import ROOT, SupervisorRuntime, factory, load_config
from speech_fixture import SpeechFixture


def delay_once(engine, stage):
    decide = engine.decide
    held = None
    injected = False

    def delayed(events, health, faults, connected, now, feedback):
        nonlocal held, injected
        r = engine.tag_recovery
        leg = ("first", "opposite", "return")[min(r.scan_leg, 2)] if r.started else "wait"
        if (not injected and r.scan_not_before is not None and stage == leg
                and (stage != "wait" or now >= r.scan_not_before - 2.)):
            if stage == "wait":
                held = held or feedback
                feedback = held
                injected = now - feedback.timestamp >= .25
            else:
                events = [e for e in events if e.source != "tracking"]
                injected = now - engine.samples["tracking"].timestamp_monotonic >= .35
            if injected:
                print("TRIAL delayed", stage, flush=True)
        d = decide(events, health, faults, connected, now, feedback)
        if injected and not delayed.observed:
            delayed.observed = d.recovery == "search_paused" and stage == leg
            assert delayed.observed, d
        if d.recovery == "search_paused":
            assert not d.motion_authorized and d.forward_mps == d.turn_rps == 0.
        return d

    delayed.observed = False
    engine.decide = delayed


def exercise(runtime, set_scene, follow, stop, ui=None, delay=None):
    def wait(label, condition, timeout=10):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            if ui:
                ui.window.update()
            snapshot = runtime.snapshot
            if snapshot and snapshot[0].recovery == "search_hold":
                progress = snapshot[0].recovery_progress
                if progress and progress.outcome in ("cancelled", "exhausted"):
                    raise AssertionError(f"{label}: {snapshot[0]}")
            if snapshot and condition(snapshot):
                print("PASS", label, snapshot[0].reason, flush=True)
                return snapshot[0]
            sleep(.02)
        raise AssertionError(f"{label}: {runtime.snapshot[0] if runtime.snapshot else 'no snapshot'}")

    voice = runtime.workers["voice"]
    wait("verified target", lambda s: s[0].blocking_sources == ("stop",), 18)
    if ui:
        ui.open_diagnostics()
    voice.emit(follow)
    wait("FOLLOW advances", lambda s: s[0].forward_mps > .1)
    for side, sign in (("left", 1), ("right", -1)):
        set_scene(f"close_{side}")
        wait(f"close {side} rotates without translation", lambda s: s[0].recovery == "centering"
             and s[0].forward_mps == 0 and sign * s[0].turn_rps > .1)
    set_scene("return")
    wait("verified FOLLOW resumes", lambda s: s[0].forward_mps > .1)

    set_scene("corner")
    wait("perpendicular path triggers tag alignment", lambda s: s[0].forward_mps == 0
         and s[0].turn_rps > .1 and s[2]["tracking"].payload.tag_visible)
    wait("recentered tag permits following", lambda s: s[0].forward_mps > .05)

    set_scene("occlude")
    waiting = wait("LOP countdown", lambda s: s[0].recovery == "search_wait")
    first = wait("occluded turn starts a rotation-only search", lambda s: s[0].recovery == "search"
                 and s[0].forward_mps == 0).turn_rps
    assert monotonic() >= waiting.scan_not_before
    origin = runtime.engine.tag_recovery.start_heading
    travel, last_yaw = 0., runtime.feedback.yaw_rad

    def measure(s):
        nonlocal travel, last_yaw
        assert s[0].forward_mps == 0, "Translation with a fully occluded tag"
        yaw = runtime.feedback.yaw_rad
        travel += abs(remainder(yaw - last_yaw, 2 * pi))
        last_yaw = yaw
        return s[0]

    wait("search reverses toward the opposite side", lambda s: measure(s).turn_rps * first < 0, 10)
    wait("return to origin", lambda s: measure(s).recovery == "search_return", 15)
    done = wait("return completed", lambda s: measure(s).recovery == "search_hold", 10)
    assert done.recovery_progress.outcome == "complete" and not done.motion_authorized, done
    if delay:
        assert runtime.engine.decide.observed and done.recovery_progress.pauses >= 1
    if ui:
        assert getattr(ui.preview, "image", None)
        print("PASS dashboard preview active", flush=True)
    sleep(.3)
    measure(runtime.snapshot)
    print(f"PASS measured sweep {degrees(travel):.1f} degrees, no translation", flush=True)
    assert 145 < degrees(travel) <= 180
    error = abs(degrees(remainder(runtime.feedback.yaw_rad - origin, 2 * pi)))
    assert error <= 1., error
    print(f"PASS return error {error:.3f} degrees", flush=True)

    set_scene("return")
    wait("verified target returns after the sweep", lambda s: s[0].forward_mps > .05)
    set_scene("occlude")
    wait("new loss starts a new search", lambda s: s[0].recovery == "search")
    voice.emit(stop)
    wait("STOP cancels search", lambda s: s[3] == stop.intent.value and not s[0].motion_authorized)
    sleep(.35)
    assert not runtime.snapshot[0].motion_authorized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("webots")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--camera-load", action="store_true")
    parser.add_argument("--delay", choices=("wait", "first", "opposite", "return"))
    args = parser.parse_args()
    os.environ["TRAC_MOTION_TRACE"] = "1"
    voice = SpeechFixture()
    follow, stop = (voice.recognize(word) for word in ("follow", "stop"))
    runtime = SupervisorRuntime(dict(load_config(profile="webots"), port=18878, preview=args.diagnostics,
                                     benchmark=True), factory)
    if args.camera_load:
        from trac_phase3.cameras.webots import WebotsCamera
        read = WebotsCamera.read_latest

        def delayed_read(camera, timeout_s):
            sleep(.09)
            return read(camera, timeout_s)

        WebotsCamera.read_latest = delayed_read
    if args.delay:
        delay_once(runtime.engine, args.delay)
    ui = None
    errors = []
    if args.diagnostics:
        from trac_phase3.dashboard import Dashboard
        ui = Dashboard(runtime)
        ui.window.report_callback_exception = lambda *error: errors.append(error)
        ui.window.update()
    with TemporaryDirectory() as temp:
        scene = Path(temp) / "scene.txt"

        def set_scene(mode):
            scene.write_text(f"- live visible {mode}", encoding="ascii")

        set_scene("ahead")
        env = dict(os.environ, TRAC_DRIVE_TRIAL="1", TRAC_TRIAL_PORT="18878", TRAC_CABINET_TRIAL="1",
                   TRAC_MECHANIC_TRIAL_FILE=str(scene), TRAC_RENDER_TRIAL="0")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        runtime.start()
        process = None
        try:
            process = subprocess.Popen([args.webots, "--batch", "--minimize", "--mode=realtime",
                                        "--stdout", "--stderr", str(ROOT / "webots/worlds/trac_cabinet.wbt")],
                                       env=env)
            exercise(runtime, set_scene, follow, stop, ui, args.delay)
            assert not errors, errors
        finally:
            if ui:
                ui.window.destroy()
            runtime.close()
            if process and process.wait(timeout=15):
                raise AssertionError("Webots failed its disconnect check")
            rows = [r for r in runtime.metrics if r.get("frame")]
            if rows:
                print("TIMING last", len(rows), "max_age_ms", round(max(r["capture_ms"] for r in rows)),
                      "skipped", sum(r["missed"] for r in rows), "max_gap_ms", round(runtime.max_gap*1000))
            if args.camera_load:
                WebotsCamera.read_latest = read


if __name__ == "__main__":
    main()
