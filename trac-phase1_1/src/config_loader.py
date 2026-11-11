from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import yaml

from .event_models import Intent

PHASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = PHASE_DIR / "config"
SETTINGS_FILE = "settings.yaml"
COMMANDS_FILE = "commands.yaml"
TOOL_STATUS_FILE = "simulated_tool_status.yaml"

_SELECT_INTENTS = {
    Intent.SELECT_ENGINE_TOOLS, Intent.SELECT_CHASSIS_TOOLS, Intent.SELECT_ELECTRICAL_TOOLS,
}


class ConfigError(ValueError):
    """Raised when a configuration file is missing"""


def normalize_phrase(text: Any) -> str:
    """Lower-case, drop punctuation, collapse whitespace"""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split())


#========================================================================= settings
@dataclass(frozen=True)
class AudioSettings:
    device: Union[None, int, str]
    sample_rate: int
    block_ms: int


@dataclass(frozen=True)
class WakeSettings:
    phrases: Tuple[str, ...]
    use_partial_results: bool
    debounce_ms: int
    cooldown_ms: int
    preroll_ms: int


@dataclass(frozen=True)
class CommandSettings:
    timeout_s: float
    use_grammar: bool


@dataclass(frozen=True)
class EvaluationSettings:
    target_accuracy_percent: float
    trial_wake_window_s: float
    false_wake_conditions: Tuple[str, ...]


@dataclass(frozen=True)
class LoggingSettings:
    directory: Path
    save_debug_audio: bool


@dataclass(frozen=True)
class Settings:
    audio: AudioSettings
    model_path: Path
    wake: WakeSettings
    command: CommandSettings
    evaluation: EvaluationSettings
    logging: LoggingSettings


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PHASE_DIR / path


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name} is not valid YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path.name} must contain a mapping at the top level")
    return data


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value


def _number(section: Mapping[str, Any], key: str, default: Any, where: str,
            low: float, high: float, integer: bool = False) -> Any:
    value = section.get(key, default)
    ok_type = isinstance(value, int) if integer else isinstance(value, (int, float))
    if isinstance(value, bool) or not ok_type or not low <= value <= high:
        kind = "an integer" if integer else "a number"
        raise ConfigError(f"{where}.{key} must be {kind} between {low:g} and {high:g}")
    return value


def _flag(section: Mapping[str, Any], key: str, default: bool, where: str) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{where}.{key} must be true or false")
    return value


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = data.get(name) or {}
    if not isinstance(section, Mapping):
        raise ConfigError(f"'{name}' must be a mapping")
    return section


def load_settings(path: Path) -> Settings:
    data = _read_yaml(path)
    audio, model = _section(data, "audio"), _section(data, "model")
    wake, command = _section(data, "wake"), _section(data, "command")
    evaluation, logging_ = _section(data, "evaluation"), _section(data, "logging")

    device = audio.get("device")
    if isinstance(device, bool) or not (device is None or isinstance(device, (int, str))):
        raise ConfigError("audio.device must be null, a device index, or part of a device name")
    if isinstance(device, str) and not device.strip():
        raise ConfigError("audio.device must not be an empty string")
    if audio.get("sample_rate", 16000) != 16000:
        raise ConfigError("audio.sample_rate must be 16000 (16 kHz mono PCM)")
    block_ms = _number(audio, "block_ms", 100, "audio", 20, 500, integer=True)

    raw_phrases = wake.get("phrases", ["trac", "track"])
    if not isinstance(raw_phrases, list) or not raw_phrases:
        raise ConfigError("wake.phrases must be a non-empty list")
    phrases = []
    for raw in raw_phrases:
        norm = normalize_phrase(_text(raw, "wake.phrases entry"))
        if not norm or " " in norm:
            raise ConfigError(f"wake phrase {raw!r} must be a single word")
        if norm not in phrases:
            phrases.append(norm)

    conditions = evaluation.get("false_wake_conditions", ["silence", "ordinary conversation",
                                                          "recorded workshop noise", "other"])
    if not isinstance(conditions, list) or not conditions or not all(isinstance(c, str) and c.strip() for c in conditions):
        raise ConfigError("evaluation.false_wake_conditions must be a non-empty list of labels")

    return Settings(
        AudioSettings(device, 16000, block_ms),
        _resolve(_text(model.get("path", "models/vosk-model-small-en-us-0.15"), "model.path")),
        WakeSettings(
            tuple(phrases), _flag(wake, "use_partial_results", True, "wake"),
            _number(wake, "debounce_ms", 800, "wake", 0, 10000, integer=True),
            _number(wake, "cooldown_ms", 1500, "wake", 0, 10000, integer=True),
            _number(wake, "preroll_ms", 500, "wake", 0, 3000, integer=True),
        ),
        CommandSettings(float(_number(command, "timeout_s", 4.0, "command", 0.5, 30)),
                        _flag(command, "use_grammar", True, "command")),
        EvaluationSettings(
            float(_number(evaluation, "target_accuracy_percent", 90, "evaluation", 1, 100)),
            float(_number(evaluation, "trial_wake_window_s", 8, "evaluation", 2, 60)),
            tuple(c.strip() for c in conditions),
        ),
        LoggingSettings(_resolve(_text(logging_.get("directory", "logs"), "logging.directory")),
                        _flag(logging_, "save_debug_audio", False, "logging")),
    )


# ----------------------------------------------------------------------- tool status
@dataclass(frozen=True)
class Compartment:
    key: str
    label: str       # e.g. "Engine Service"
    category: str    # e.g. "Engine Tools"
    present: int
    total: int

    def line(self) -> str:
        return f"{self.category} \u2014 {self.present} of {self.total} present"


@dataclass(frozen=True)
class ToolStatus:
    banner: str
    compartments: Mapping[str, Compartment]

    def report(self, compartment_key: Optional[str] = None) -> str:
        """Clearly labelled simulated report for one compartment, or all of them."""
        if compartment_key is not None:
            return f"{self.banner} {self.compartments[compartment_key].line()}."
        return f"{self.banner} " + "; ".join(c.line() for c in self.compartments.values()) + "."


def load_tool_status(path: Path) -> ToolStatus:
    data = _read_yaml(path)
    if data.get("simulation_only") is not True:
        raise ConfigError(f"{path.name}: 'simulation_only' must be true in Phase 1.1")
    banner = _text(data.get("banner"), "banner")
    raw = data.get("compartments")
    if not isinstance(raw, Mapping) or not raw:
        raise ConfigError(f"{path.name}: 'compartments' must be a non-empty mapping")
    compartments: Dict[str, Compartment] = {}
    for key, item in raw.items():
        if not isinstance(item, Mapping):
            raise ConfigError(f"compartments.{key} must be a mapping")
        present, total = item.get("present"), item.get("total")
        for name, value in (("present", present), ("total", total)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"compartments.{key}.{name} must be a non-negative integer")
        if present > total:
            raise ConfigError(f"compartments.{key}: present ({present}) exceeds total ({total})")
        compartments[str(key)] = Compartment(
            str(key), _text(item.get("label"), f"compartments.{key}.label"),
            _text(item.get("category"), f"compartments.{key}.category"), present, total,
        )
    return ToolStatus(banner, compartments)


# ------------------------------------------------------------------------- commands
@dataclass(frozen=True)
class CommandSpec:
    intent: Intent
    command_phrase: str
    display_phrase: str
    accepted_phrases: Tuple[str, ...]   # normalized, WITHOUT the wake word; includes command_phrase
    simulated_output: str
    compartment: Optional[str]
    future_integration: str


@dataclass(frozen=True)
class CommandSet:
    commands: Tuple[CommandSpec, ...]
    not_recognized_message: str
    timeout_message: str

    def spec_for(self, intent: Intent) -> CommandSpec:
        for spec in self.commands:
            if spec.intent == intent:
                return spec
        raise KeyError(intent)

    def accepted_phrases(self) -> Tuple[str, ...]:
        return tuple(p for spec in self.commands for p in spec.accepted_phrases)


def load_command_set(path: Path, tool_status: Optional[ToolStatus] = None,
                     wake_phrases: Tuple[str, ...] = ()) -> CommandSet:
    data = _read_yaml(path)
    messages = _section(data, "messages")
    raw_commands = data.get("commands")
    if not isinstance(raw_commands, list) or not raw_commands:
        raise ConfigError("'commands' must be a non-empty list")

    specs, seen_intents, seen_phrases = [], set(), {}
    for i, item in enumerate(raw_commands):
        where = f"commands[{i}]"
        if not isinstance(item, Mapping):
            raise ConfigError(f"{where} must be a mapping")
        try:
            intent = Intent(item.get("intent"))
        except ValueError:
            raise ConfigError(f"{where}.intent {item.get('intent')!r} is not a known intent ID") from None
        if intent in seen_intents:
            raise ConfigError(f"{where}: duplicate intent {intent.value}")
        seen_intents.add(intent)
        command_phrase = _text(item.get("command_phrase"), f"{where}.command_phrase")
        variants = item.get("accepted_variants") or []
        if not isinstance(variants, list):
            raise ConfigError(f"{where}.accepted_variants must be a list")
        phrases = []
        for raw in [command_phrase, *variants]:
            norm = normalize_phrase(_text(raw, f"{where} phrase"))
            if not norm:
                raise ConfigError(f"{where}: phrase {raw!r} has no letters or digits")
            if norm.split()[0] in wake_phrases:
                raise ConfigError(f"{where}: command phrase {raw!r} must not start with a wake word")
            if seen_phrases.get(norm, intent) != intent:
                raise ConfigError(f"Phrase {norm!r} maps to both {seen_phrases[norm].value} and {intent.value}")
            seen_phrases[norm] = intent
            if norm not in phrases:
                phrases.append(norm)
        compartment = item.get("compartment")
        if intent in _SELECT_INTENTS:
            if not isinstance(compartment, str):
                raise ConfigError(f"{where}: {intent.value} needs a 'compartment' key")
            if tool_status is not None and compartment not in tool_status.compartments:
                raise ConfigError(f"{where}: compartment {compartment!r} missing from {TOOL_STATUS_FILE}")
        specs.append(CommandSpec(
            intent, command_phrase, _text(item.get("display_phrase", f"TRAC, {command_phrase}"), f"{where}.display_phrase"),
            tuple(phrases), _text(item.get("simulated_output"), f"{where}.simulated_output"),
            compartment, str(item.get("future_integration", "")),
        ))

    missing = [i.value for i in Intent if i not in seen_intents]
    if missing:
        raise ConfigError(f"commands.yaml is missing intent(s): {', '.join(missing)}")
    return CommandSet(tuple(specs), _text(messages.get("not_recognized"), "messages.not_recognized"),
                      _text(messages.get("timeout"), "messages.timeout"))


@dataclass(frozen=True)
class AppConfig:
    settings: Settings
    commands: CommandSet
    tool_status: ToolStatus

    def with_overrides(self, *, model_path: Optional[Path] = None, logs_dir: Optional[Path] = None,
                       device: Union[None, int, str] = None) -> "AppConfig":
        s = self.settings
        if model_path is not None:
            s = dataclasses.replace(s, model_path=Path(model_path))
        if logs_dir is not None:
            s = dataclasses.replace(s, logging=dataclasses.replace(s.logging, directory=Path(logs_dir)))
        if device is not None:
            s = dataclasses.replace(s, audio=dataclasses.replace(s.audio, device=device))
        return dataclasses.replace(self, settings=s)


def load_all(config_dir: Optional[Path] = None) -> AppConfig:
    config_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    settings = load_settings(config_dir / SETTINGS_FILE)
    tool_status = load_tool_status(config_dir / TOOL_STATUS_FILE)
    commands = load_command_set(config_dir / COMMANDS_FILE, tool_status, settings.wake.phrases)
    return AppConfig(settings, commands, tool_status)
