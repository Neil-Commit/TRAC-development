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
        device = pick_device(list_input_devices(), settings.audio.device)
        if device is None:
            raise RuntimeError("No configured microphone available")
        mic = AudioCapture(settings.audio.sample_rate, settings.audio.block_ms)
        try:
            mic.open(device)
            while not self.done.is_set():
                if mic.status != MicStatus.CONNECTED or mic.dropped_chunks:
                    raise RuntimeError("Microphone disconnected or audio lost")
                try:
                    chunk = mic.chunks.get(timeout=.10)
                except Empty:
                    continue
                stamp = monotonic() - mic.chunks.qsize() * settings.audio.block_ms / 1000
                events = engine.process_audio(chunk)
                if mic.dropped_chunks or monotonic() - stamp >= self.ttl:
                    raise RuntimeError("Speech processing fell behind")
                self.emit()
                for event in events:
                    if isinstance(event, CommandFinished):
                        intent = translate(event, app)
                        if intent:
                            self.emit(intent, stamp)
        finally:
            mic.close()
