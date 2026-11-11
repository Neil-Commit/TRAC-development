"""Offline speech recognition with Vosk - erm this shit not mine got it elsewhere and made it work with TRAC."""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Set
from .config_loader import CommandSet, Settings
from .event_models import Intent

MODEL_HELP = (
    "Download 'vosk-model-small-en-us-0.15' from https://alphacephei.com/vosk/models, unzip it, and "
    "place the folder at {path} (or run: python scripts/download_model.py)."
)

class RecognizerError(RuntimeError):
    """Raised when the speech engine or model cannot be used (message is user-facing)."""
class WakeRecognizer(Protocol):
    def feed(self, pcm: bytes) -> Optional[str]:
        """Process audio; return the wake word heard (lower-case) or None."""
    def reset(self) -> None: ...


class CommandRecognizer(Protocol):
    def start(self) -> None: ...
    def feed(self, pcm: bytes) -> Optional[str]:
        """Process audio; return text only when Vosk closes an utterance (end of speech), else None."""
    def flush(self) -> str:
        """Force out whatever has been heard so far (used at the command timeout)."""


@dataclass(frozen=True)
class GrammarPlan:
    phrases: List[str]                                              # phrases handed to Vosk
    dropped: List[str] = field(default_factory=list)                # phrases using out-of-vocabulary words
    uncovered_intents: List[Intent] = field(default_factory=list)   # commands left with no usable phrase


def load_model_vocabulary(model_dir: Path) -> Optional[Set[str]]:
    """Words the model knows (graph/words.txt), or None if the file is unavailable."""
    for candidate in (model_dir / "graph" / "words.txt", model_dir / "words.txt"):
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8", errors="ignore") as fh:
                return {line.split()[0] for line in fh if line.strip()}
    return None


def _usable(phrase: str, vocabulary: Optional[Set[str]]) -> bool:
    return vocabulary is None or all(w in vocabulary for w in phrase.split())


def plan_wake_grammar(wake_phrases: Sequence[str], vocabulary: Optional[Set[str]] = None) -> GrammarPlan:
    """Wake words missing from the model vocabulary are ignored by Vosk, so drop and report them.
    'TRAC' is often one of them, which is why the accent alias 'track' is configured too."""
    usable = [p for p in wake_phrases if _usable(p, vocabulary)]
    return GrammarPlan(usable, [p for p in wake_phrases if p not in usable])


def plan_command_grammar(commands: CommandSet, vocabulary: Optional[Set[str]] = None) -> GrammarPlan:
    phrases: List[str] = []
    dropped: List[str] = []
    uncovered: List[Intent] = []
    for spec in commands.commands:
        usable = [p for p in spec.accepted_phrases if _usable(p, vocabulary)]
        dropped.extend(p for p in spec.accepted_phrases if p not in usable)
        phrases.extend(usable)
        if not usable:
            uncovered.append(spec.intent)
    return GrammarPlan(phrases, dropped, uncovered)


class VoskWakeRecognizer:
    """Continuous wake-word spotter. Not thread-safe: use from the engine thread only."""

    def __init__(self, vosk, model, rate: int, wake_words: Sequence[str], use_partial: bool):
        self._words = set(wake_words)
        self._use_partial = use_partial
        self._rec = vosk.KaldiRecognizer(model, rate, json.dumps(list(wake_words) + ["[unk]"]))

    def feed(self, pcm: bytes) -> Optional[str]:
        if self._rec.AcceptWaveform(pcm):
            text = json.loads(self._rec.Result()).get("text", "")
        elif self._use_partial:
            text = json.loads(self._rec.PartialResult()).get("partial", "")
        else:
            return None
        for token in text.split():
            if token in self._words:
                return token
        return None

    def reset(self) -> None:
        self._rec.Reset()


class VoskCommandRecognizer:
    def __init__(self, vosk, model, rate: int, phrases: Sequence[str], use_grammar: bool):
        if use_grammar:
            self._rec = vosk.KaldiRecognizer(model, rate, json.dumps(list(phrases) + ["[unk]"]))
        else:
            self._rec = vosk.KaldiRecognizer(model, rate)

    def start(self) -> None:
        self._rec.Reset()

    def feed(self, pcm: bytes) -> Optional[str]:
        if self._rec.AcceptWaveform(pcm):
            return json.loads(self._rec.Result()).get("text", "").strip()
        return None

    def flush(self) -> str:
        return json.loads(self._rec.FinalResult()).get("text", "").strip()


class VoskBackend:
    """Loads the model once and builds both recognizers. Raises RecognizerError with actionable text."""

    def __init__(self, model_dir: Path, settings: Settings, commands: CommandSet):
        try:
            import vosk
        except ImportError as exc:
            raise RecognizerError("The 'vosk' package is not installed. "
                                  "Run: pip install -r requirements.txt") from exc
        model_dir = Path(model_dir)
        if not all((model_dir / sub).is_dir() for sub in ("am", "conf", "graph")):
            raise RecognizerError(f"Vosk model not found or incomplete at {model_dir}. "
                                  + MODEL_HELP.format(path=model_dir))
        vosk.SetLogLevel(-1)
        try:
            model = vosk.Model(str(model_dir))
        except Exception as exc:
            raise RecognizerError(f"Vosk could not load the model at {model_dir}: {exc}") from exc

        vocab = load_model_vocabulary(model_dir)
        self.wake_plan = plan_wake_grammar(settings.wake.phrases, vocab)
        self.command_plan = plan_command_grammar(commands, vocab)
        self.warnings: List[str] = []
        if self.wake_plan.dropped:
            self.warnings.append("Wake word(s) not in the model vocabulary and ignored: "
                                 + ", ".join(self.wake_plan.dropped) + ".")
        if self.command_plan.dropped:
            self.warnings.append("Command phrase(s) not in the model vocabulary: "
                                 + ", ".join(self.command_plan.dropped) + ".")
        if not self.wake_plan.phrases:
            raise RecognizerError("None of the wake words (" + ", ".join(settings.wake.phrases)
                                  + ") is in the model vocabulary. Add words the model knows to wake.phrases.")
        if self.command_plan.uncovered_intents:
            raise RecognizerError("No speakable phrase for: "
                                  + ", ".join(i.value for i in self.command_plan.uncovered_intents)
                                  + ". Add accepted_variants in commands.yaml using words the model knows.")

        rate = settings.audio.sample_rate
        self.wake: WakeRecognizer = VoskWakeRecognizer(
            vosk, model, rate, self.wake_plan.phrases, settings.wake.use_partial_results)
        self.command: CommandRecognizer = VoskCommandRecognizer(
            vosk, model, rate, self.command_plan.phrases, settings.command.use_grammar)
