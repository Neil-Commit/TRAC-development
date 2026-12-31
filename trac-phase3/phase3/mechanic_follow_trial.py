"""Trace the cabinet's rendered mechanic, Vosk, supervisor and wheel movement."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from drive_trial import ROOT, SupervisorRuntime, factory, load_config
from speech_fixture import SpeechFixture


def exercise(runtime, set_scene, follow, stop, baseline, ui=None):
    def pause(seconds):
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            if ui:
                ui.window.update()
            sleep(.02)

    def await_state(description, condition, timeout=10):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            snapshot = runtime.snapshot
            if snapshot and condition(snapshot):
                print("PASS", description, flush=True)
                return snapshot
            pause(.02)
        raise AssertionError(f"{description}: {runtime.snapshot}")

    voice = runtime.workers["voice"]
    await_state("bridge connected while camera starts",
                lambda s: s[1]["actuator"].state.value == "HEALTHY"
                and s[1]["voice"].state.value == "HEALTHY" and not s[2].get("tracking"))
    voice.emit(follow)
    acknowledged = await_state("FOLLOW recognized", lambda s: s[3] == follow.intent.value)
    print("EARLY FOLLOW", acknowledged[4], flush=True)
    set_scene("- live visible")
    if baseline:
        assert acknowledged[4] == "Command blocked until ready"
        await_state("tracking recovered but FOLLOW was lost",
                    lambda s: s[0].blocking_sources == ("stop",))
        voice.emit(follow)
    await_state("valid tracking and forward motion", lambda s: s[0].forward_mps > .1)
    set_scene("W live visible")
    if ui:
        before = runtime.engine.generations.copy()
        ui.open_diagnostics()
        pause(.75)
        assert getattr(ui.preview, "image", None), "Camera preview did not render"
        ui.close_diagnostics()
        assert not ui.preview_control.is_set() and ui.diagnostic is None
        assert runtime.engine.generations == before and runtime.engine.state.follow
        print("PASS Diagnostic Mode toggled during active FOLLOW without restart", flush=True)
    pause(1.)
    set_scene("- live visible")
    voice.emit(stop)
    await_state("STOP requests zero", lambda s: s[3] == stop.intent.value and not s[0].motion_authorized)
    pause(.45)

    await_state("tracking still valid", lambda s: s[0].blocking_sources == ("stop",))
    voice.emit(follow)
    await_state("second FOLLOW moves", lambda s: s[0].forward_mps > .04)
    pause(.20)
    set_scene("- live hide")
    await_state("hidden tag stops translation", lambda s: s[2].get("tracking")
                and not s[2]["tracking"].payload.tag_visible and s[0].forward_mps == 0.)
    pause(.5)
    set_scene("W live visible")
    await_state("restored tag allows movement", lambda s: s[0].forward_mps > .04)
    pause(.20)
    set_scene("- live visible")
    voice.emit(stop)
    await_state("final STOP requests zero", lambda s: s[3] == stop.intent.value and not s[0].motion_authorized)


def approach(runtime, set_scene, follow, stop):
    """Exercise an unmodified 1 m approach in the cabinet world. Measure distinct camera frames."""
    voice = runtime.workers["voice"]
    set_scene("- live visible")
    deadline = monotonic() + 22.
    commanded = moved = False
    last = near = verified = 0
    settled = None
    while monotonic() < deadline:
        sleep(.02)
        snap = runtime.snapshot
        if not snap or "tracking" not in snap[2]:
            continue
        d, _, samples, _, _, wheels, *_ = snap
        event = samples["tracking"]
        if event.sequence == last:
            continue
        last = event.sequence
        p = event.payload
        if not commanded and d.blocking_sources == ("stop",) and p.suggested_forward_mps > 0:
            voice.emit(follow)
            commanded = True
        if d.forward_mps > 0:
            assert p.person_verified and p.tag_visible and p.distance_m > 1.
            moved = True
        if moved and p.distance_m is not None and .90 <= p.distance_m <= 1.30:
            near += 1
            verified += int(p.person_verified)
        if (moved and p.person_verified and p.tracking_state == "DISTANCE_HOLD"
                and .90 <= p.distance_m <= 1.10 and not any(wheels) and runtime.engine.state.follow):
            if settled is None:
                settled = event.timestamp_monotonic
            if event.timestamp_monotonic - settled >= 1.:
                print(f"PASS cabinet verified hold {p.distance_m:.3f} m, wheels {wheels}, "
                      f"near verified {verified}/{near}", flush=True)
                voice.emit(stop)
                return
        else:
            settled = None
    raise AssertionError(f"Cabinet approach incomplete, near verified {verified}/{near}, {runtime.snapshot[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("webots")
    parser.add_argument("--dashboard", action="store_true", help="Exercise the real dashboard for 61 seconds")
    parser.add_argument("--baseline", action="store_true", help="Expect the previous early-FOLLOW rejection")
    parser.add_argument("--near", action="store_true", help="Require a verified 1 m hold for one second")
    args = parser.parse_args()
    if args.near and (args.baseline or args.dashboard):
        parser.error("Run the near-distance check separately")
    os.environ["TRAC_MOTION_TRACE"] = "1"
    fixture = SpeechFixture()
    follow, stop = (fixture.recognize(word) for word in ("follow", "stop"))
    cfg = dict(load_config(profile="webots"), port=18870, preview=args.dashboard)
    runtime = SupervisorRuntime(cfg, factory)
    with TemporaryDirectory() as temp:
        scene = Path(temp) / "scene.txt"

        def set_scene(text):
            scene.write_text(text, encoding="ascii")

        set_scene("- wait visible")
        env = dict(os.environ, TRAC_DRIVE_TRIAL="1", TRAC_TRIAL_PORT="18870", TRAC_CABINET_TRIAL="1",
                   TRAC_MECHANIC_TRIAL_FILE=str(scene), TRAC_RENDER_TRIAL="0")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        ui = None
        if args.dashboard:
            from trac_phase3.dashboard import Dashboard
            ui = Dashboard(runtime)
            errors = []
            ui.window.report_callback_exception = lambda *error: errors.append(error)
            ui.window.update()
            console = ui.console
            def dimensions():
                return (ui.window.winfo_width(), ui.window.winfo_height(), console.winfo_rooty()-ui.window.winfo_rooty(),
                        console.winfo_width(), console.winfo_height())

            bounds = dimensions()
            print("DASHBOARD", ui.window.geometry(), bounds, "dpi", ui.window.winfo_fpixels("1i"), flush=True)
            assert not ui.diagnostics_enabled.get() and not ui.preview_control.is_set()
        runtime.start()
        proc = None
        started = monotonic()
        try:
            proc = subprocess.Popen([args.webots, "--batch", "--minimize", "--mode=realtime",
                                     "--stdout", "--stderr", str(ROOT / "webots/worlds/trac_cabinet.wbt")],
                                    env=env)
            if args.near:
                approach(runtime, set_scene, follow, stop)
            else:
                exercise(runtime, set_scene, follow, stop, args.baseline, ui)
            if ui:
                elapsed = 0.
                scroll_checked = False
                while elapsed < 61.:
                    if elapsed > 12. and not scroll_checked:
                        console.yview_moveto(0.)
                        scroll_checked = True
                    runtime.workers["voice"].say("tool status")
                    next_event = monotonic() + 1.
                    while monotonic() < next_event:
                        ui.window.update()
                        assert ui.console is console
                        current = dimensions()
                        assert bounds == current, (bounds, current, ui.window.geometry())
                        assert not errors, errors
                        assert not ui.preview_control.is_set(), (elapsed, ui.diagnostics_enabled.get(),
                                                                 ui.diagnostic is not None)
                        assert runtime.preview.qsize() <= 1, (elapsed, runtime.preview.qsize())
                        assert runtime.output.epoch == 0
                        if scroll_checked:
                            assert console.yview()[0] == 0., "New events moved the scrolled console"
                        sleep(.025)
                    elapsed = monotonic() - started
                log = console.get("1.0", "end")
                assert "Voice: FOLLOW" in log and "Voice: STOP" in log and "Voice: QUERY STATUS" in log
                assert scroll_checked and len(log.splitlines()) <= 121
                print(f"PASS dashboard stable {elapsed:.1f}s, same console and dimensions", flush=True)
            else:
                sleep(.35)
        finally:
            if ui:
                ui.window.destroy()
            runtime.close()
            if proc and proc.wait(timeout=15):
                raise AssertionError("Webots bridge verification failed")


if __name__ == "__main__":
    main()
