from dataclasses import replace
from pathlib import Path
from queue import Empty
import sys
from time import monotonic
from ..contracts import VoiceIntent, Intent
from ..worker import Worker


def translate(event, app) -> VoiceIntent | None:
    """Forward accepted Phase 1.1 intents. The supervisor owns the follow state."""
    if event.kind.value != "COMMAND_ACCEPTED" or event.intent is None:
        return None
    spec = app.commands.spec_for(event.intent)
    intent = Intent(event.intent.value)
    report = app.tool_status.report() if intent == Intent.QUERY_STATUS else ""
    return VoiceIntent(intent, spec.compartment, spec.display_phrase, report)


class VoiceAdapter(Worker):
    def __init__(self, cfg, frames):
        super().__init__("voice", cfg["voice_ttl_s"])
        self.cfg = cfg
        self.root = Path(cfg["phase1_root"])

    def run(self):
        sys.path.insert(0, str(self.root))
        try:
            from src.config_loader import load_all
            from src.audio_input import AudioCapture, MicStatus, pick_device, list_input_devices
            from src.command_processor import CommandProcessor
            from src.listening_engine import ListeningEngine, EngineConfig, CommandFinished
            from src.recognizer import VoskBackend
        finally:
            sys.path.remove(str(self.root))
        if Path(sys.modules["src.config_loader"].__file__).resolve().parents[1] != self.root:
            raise RuntimeError("Wrong Phase 1 package loaded")
        app = load_all(self.root / "config")
        settings = app.settings
        backend = VoskBackend(settings.model_path, settings, app.commands)
        processor = CommandProcessor(app.commands, app.tool_status)
        engine = ListeningEngine(replace(EngineConfig.from_settings(settings), keep_command_audio=False),
                                 backend.wake, backend.command, processor.mapper.map)
        devices = list_input_devices()
        wanted = self.cfg.get("microphone", settings.audio.device)
        if self.cfg["profile"].startswith("pi-") and not isinstance(wanted, int):
            matches = [d for d in devices if wanted and wanted.casefold() in d.name.casefold()]
            if len(matches) != 1:
                raise RuntimeError("Set microphone to a unique clip microphone name in the Pi profile")
            device = matches[0]
        else:
            device = pick_device(devices, wanted)
        if device is None:
            raise RuntimeError("No configured microphone available")
        mic = AudioCapture(settings.audio.sample_rate, settings.audio.block_ms, timed_blocks=5)
        try:
            mic.open(device)
            while not self.done.is_set():
                if mic.status != MicStatus.CONNECTED or mic.dropped_chunks:
                    raise RuntimeError("Microphone disconnected or audio lost")
                try:
                    stamp, chunk = mic.chunks.get(timeout=.10)
                except Empty:
                    continue
                if not 0 <= monotonic() - stamp < self.cfg["audio_max_age_s"]:
                    raise RuntimeError("Expired microphone block")
                events = engine.process_audio(chunk)
                if mic.dropped_chunks or monotonic() - stamp >= self.cfg["audio_max_age_s"]:
                    raise RuntimeError("Speech processing fell behind")
                self.emit()
                for event in events:
                    if isinstance(event, CommandFinished):
                        intent = translate(event, app)
                        if intent:
                            if intent.report and self.cfg["access"] == "disabled":
                                intent = replace(intent, report="Hardware inventory unavailable")
                            self.emit(intent, stamp)
        finally:
            mic.close()
