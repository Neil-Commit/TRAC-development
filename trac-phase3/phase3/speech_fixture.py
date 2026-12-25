"""Optional Windows speech fixture. No microphone, sound output or audio files."""
from base64 import b64decode
from subprocess import check_output

from src.config_loader import load_all
from src.recognizer import VoskBackend
from src.command_processor import CommandProcessor
from src.listening_engine import CommandFinished, ListeningEngine, EngineConfig
from trac_phase3.workers.voice_adapter import translate


EXPECTED = {
    "follow": "FOLLOW_REQUEST", "stop": "SAFE_STOP_REQUEST",
    "engine tools": "SELECT_ENGINE_TOOLS", "chassis tools": "SELECT_CHASSIS_TOOLS",
    "electrical tools": "SELECT_ELECTRICAL_TOOLS", "close drawer": "CLOSE_COMPARTMENT",
    "tool status": "QUERY_TOOL_STATUS", "cancel": "CANCEL_PENDING_ACTION",
}


def synthesize(word):
    if word != "track" and word not in EXPECTED:
        raise ValueError(word)
    script = r"""
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$buffer = New-Object System.IO.MemoryStream
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$speaker.SetOutputToAudioStream($buffer, $format)
$speaker.Speak('WORD')
$speaker.Dispose()
[Convert]::ToBase64String($buffer.ToArray())
"""
    return b64decode(check_output(["powershell.exe", "-NoProfile", "-NonInteractive",
                                  "-Command", script.replace("WORD", word)]))


class SpeechFixture:
    def __init__(self, words=("follow", "stop")):
        self.audio = {word: synthesize(word) for word in ("track", *words)}
        self.app = load_all()
        settings = self.app.settings
        backend = VoskBackend(settings.model_path, settings, self.app.commands)
        processor = CommandProcessor(self.app.commands, self.app.tool_status)
        self.engine = ListeningEngine(EngineConfig.from_settings(settings), backend.wake,
                                      backend.command, processor.mapper.map)

    def recognize(self, word):
        pcm = bytes(64000) + self.audio["track"] + bytes(9600) + self.audio[word] + bytes(144000)
        results = []
        for index in range(0, len(pcm), 3200):
            for event in self.engine.process_audio(pcm[index:index+3200]):
                if isinstance(event, CommandFinished):
                    result = translate(event, self.app)
                    if result:
                        results.append(result)
        expected = EXPECTED[word]
        if len(results) != 1 or results[0].intent.value != expected:
            raise RuntimeError(f"Vosk failed to recognize synthetic {word}: {results}")
        print("TRIAL synthetic speech recognized", expected, flush=True)
        return results[0]
