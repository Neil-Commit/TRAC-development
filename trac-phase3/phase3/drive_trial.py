"""Run the real tracking worker against Webots with explicit test voice input."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from trac_phase3.registry import build, load_config

sys.path.insert(0, str(load_config()["phase1_root"]))
from src.command_processor import CommandProcessor
from src.config_loader import load_all
from trac_phase3.runtime import SupervisorRuntime
from trac_phase3.worker import Worker
from trac_phase3.workers.voice_adapter import translate


class ScriptedVoice(Worker):
    fixture = None

    def run(self):
        while not self.done.wait(.05):
            self.emit()

    def say(self, command):
        if self.fixture is not None:
            self.emit(self.fixture.recognize(command))
            return
        app = load_all()
        processor = CommandProcessor(app.commands, app.tool_status)
        event = processor.process_text("track " + command, app.settings.wake.phrases)
        self.emit(translate(event, app))


def factory(cfg, frames):
    workers, types, output = build(cfg, frames)
    workers["voice"] = ScriptedVoice("voice", 1.5)
    return workers, types, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("webots", help="Webots executable")
    parser.add_argument("--bridge-port", type=int, default=8765,
                        help="Local bridge port for an isolated trial")
    parser.add_argument("--synthetic-speech", action="store_true")
    parser.add_argument("--person-detector-model", type=Path, help="Exercise the diagnostic tab during the drive trial")
    parser.add_argument("--approach", type=float, choices=(1.0, 1.3),
                        help="Observe one approach to this following distance instead of testing STOP")
    parser.add_argument("--height", type=float, choices=(1., 1.05, 1.1, 1.15, 1.17, 1.2, 1.25))
    args = parser.parse_args()
    cfg = load_config(profile="webots")
    if args.height is None:
        args.height = cfg["cabinet_geometry"]["camera_height_m"]
    if not 1 <= args.bridge_port <= 65534:
        parser.error("Invalid bridge port")
    cfg["port"] = args.bridge_port
    if args.person_detector_model:
        cfg["person_detector_model"] = args.person_detector_model.resolve()
    if args.approach:
        cfg["desired_distance_m"] = args.approach
    runtime = SupervisorRuntime(cfg, factory)
    ui = None
    if args.person_detector_model:
        from trac_phase3.dashboard import Dashboard
        ui = Dashboard(runtime)
        ui.window.withdraw()
        ui.open_diagnostics()
        ui.diagnostic.withdraw()
    detector_seen = False
    voice = runtime.workers["voice"]
    if args.synthetic_speech:
        from speech_fixture import SpeechFixture
        voice.fixture = SpeechFixture()
    runtime.start()
    try:
        env = dict(os.environ, TRAC_DRIVE_TRIAL="1", TRAC_TRIAL_HEIGHT=str(args.height),
                   TRAC_RENDER_TRIAL="0", TRAC_APPROACH_TRIAL=str(int(bool(args.approach))))
        env["TRAC_TRIAL_PORT"] = str(args.bridge_port)
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        proc = subprocess.Popen([args.webots, "--batch", "--minimize", "--mode=realtime", "--stdout", "--stderr",
                                 str(ROOT / "webots/worlds/trac_workshop.wbt")], env=env)
        stage, since = 0, monotonic()
        deadline = since + 32
        while monotonic() < deadline and proc.poll() is None:
            sleep(.05)
            if ui is not None:
                ui.window.update()
                text = ui.person_status.cget("text")
                if not detector_seen and "person regions" in text:
                    detector_seen = True
                    print("TRIAL person detector tab:", text, flush=True)
            snap, lines = runtime.read()
            for name, line in lines:
                if name in ("supervisor", "tracking"):
                    print(name, line, flush=True)
            if not snap:
                continue
            d, health, samples, *_ = snap
            if stage == 0 and d.blocking_sources == ("stop",) and samples["tracking"].payload.suggested_forward_mps > 0:
                voice.say("follow")
                stage = 1
            elif stage == 1 and d.motion_authorized:
                stage, since = 2, monotonic()
            elif stage == 2 and args.approach:
                if monotonic() - since > 7:
                    obs = samples["tracking"].payload
                    print("TRIAL approach", args.height, args.approach, obs.distance_m, obs.status,
                          d.reason, d.forward_mps, d.turn_rps, flush=True)
                    stage = 7
                    break
            elif stage == 2 and monotonic() - since > .35 and d.motion_authorized:
                voice.say("stop")
                stage = 3
            elif stage == 3 and "stop" in d.blocking_sources and not d.motion_authorized:
                stage, since = 4, monotonic()
            elif stage == 4 and monotonic() - since > .4:
                voice.say("follow")
                stage = 5
            elif stage == 5 and d.motion_authorized:
                stage, since = 6, monotonic()
            elif stage == 6 and monotonic() - since > .25 and d.motion_authorized:
                print("TRIAL closing supervisor while moving", flush=True)
                stage = 7
                break
    finally:
        runtime.close()
        if ui is not None:
            ui.window.destroy()
    if proc.wait(timeout=30) or stage != 7:
        raise RuntimeError(f"Webots trial stopped at stage {stage}")
    if args.person_detector_model and not detector_seen:
        raise RuntimeError("Person detector tab did not display a fresh result")


if __name__ == "__main__":
    main()
