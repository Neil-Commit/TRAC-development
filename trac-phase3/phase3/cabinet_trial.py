"""Exercise a rendered Webots cabinet using Phase 1.1 commands. No live microphone."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from drive_trial import ROOT, SupervisorRuntime, factory, load_config


def exercise(runtime, disconnect, approach_s=.25):
    voice = runtime.workers["voice"]

    def say(word):
        print("TRIAL", word, flush=True)
        voice.say(word)

    def wait(label, condition, timeout=7):
        deadline = monotonic() + timeout
        snap = None
        while monotonic() < deadline:
            sleep(.025)
            snap, lines = runtime.read()
            for source, line in lines:
                if source in ("actuator", "voice") or (source == "supervisor" and "#" not in line):
                    print(source, line, flush=True)
            if not snap:
                continue
            d = snap[0]
            if any(item.state in ("OPENING", "CLOSING", "OPEN", "HALTED") for item in d.drawers):
                if d.motion_authorized or d.forward_mps or d.turn_rps:
                    raise AssertionError("Wheels authorized during access")
            if condition(d, snap):
                print("PASS", label, d.drawers, flush=True)
                return
        raise RuntimeError(f"Timed out: {label}, {snap and snap[:2]}")

    def drawer(i, state):
        wait(state, lambda d, s: d.drawers[i].state == state)

    wait("verified", lambda d, s: d.blocking_sources == ("stop",) and
         s[2]["tracking"].payload.suggested_forward_mps > 0, 22)
    say("follow")
    wait("following", lambda d, s: d.motion_authorized)
    sleep(approach_s)
    for i, phrase in enumerate(("engine tools", "chassis tools", "electrical tools")):
        say(phrase)
        wait("extending", lambda d, s: d.drawers[i].state == "OPENING" and d.drawers[i].percent >= 25)
        if disconnect == "opening":
            return
        if i == 2:
            say("stop")
            drawer(i, "HALTED")
            say(phrase)
        drawer(i, "OPEN")
        if i == 0:
            say("follow")
            wait("follow rejected", lambda d, s: s[4] == "Close drawer first" and not d.motion_authorized)
            say("chassis tools")
            wait("switch rejected", lambda d, s: s[4] == "Close ENGINE drawer first")
            say("tool status")
            wait("inventory", lambda d, s: s[3] == "QUERY_TOOL_STATUS" and bool(s[4]))
        say("close drawer")
        wait("retracting", lambda d, s: d.drawers[i].state == "CLOSING" and d.drawers[i].percent <= 75)
        if disconnect == "closing":
            return
        drawer(i, "CLOSED")
        sleep(.05)
    wait("still stopped", lambda d, s: d.blocking_sources == ("stop",))
    say("follow")
    wait("fresh follow", lambda d, s: d.motion_authorized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("webots")
    parser.add_argument("--synthetic-speech", action="store_true")
    parser.add_argument("--disconnect", choices=("opening", "closing"))
    parser.add_argument("--approach-seconds", type=float, default=.25,
                        help="Delay between the first FOLLOW decision and the engine request")
    args = parser.parse_args()
    if not 0 <= args.approach_seconds <= 1:
        parser.error("Choose an approach delay from zero to one second")
    runtime = SupervisorRuntime(load_config(profile="webots"), factory)
    if args.synthetic_speech:
        from speech_fixture import EXPECTED, SpeechFixture
        runtime.workers["voice"].fixture = SpeechFixture(EXPECTED)
    env = dict(os.environ, TRAC_DRIVE_TRIAL="0", TRAC_RENDER_TRIAL="0", TRAC_CABINET_TRIAL="1")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    runtime.start()
    try:
        proc = subprocess.Popen([args.webots, "--batch", "--minimize", "--mode=realtime", "--stdout", "--stderr",
                                 str(ROOT / "webots/worlds/trac_cabinet.wbt")], env=env)
        try:
            exercise(runtime, args.disconnect, args.approach_seconds)
        finally:
            runtime.close()
        if proc.wait(timeout=20):
            raise RuntimeError("Webots cabinet checks failed")
    finally:
        if not runtime.done.is_set():
            runtime.close()


if __name__ == "__main__":
    main()
