import copy

import pytest
import yaml

from src.config_loader import (DEFAULT_CONFIG_DIR, ConfigError, load_all, load_command_set, load_settings,
                               load_tool_status, normalize_phrase)

SET = yaml.safe_load((DEFAULT_CONFIG_DIR / "settings.yaml").read_text())
CMD = yaml.safe_load((DEFAULT_CONFIG_DIR / "commands.yaml").read_text())
TOOLS = yaml.safe_load((DEFAULT_CONFIG_DIR / "simulated_tool_status.yaml").read_text(encoding="utf-8"))


def write(tmp_path, data, name):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_shipped_config_holds_every_adjustable_value(config):
    s = config.settings
    assert s.audio.device is None and s.audio.sample_rate == 16000 and s.audio.block_ms == 100
    assert s.wake.phrases == ("trac", "track")
    assert (s.wake.debounce_ms, s.wake.cooldown_ms, s.wake.preroll_ms) == (800, 1500, 500)
    assert s.command.timeout_s == 4.0 and s.command.use_grammar is True
    assert s.evaluation.target_accuracy_percent == 90 and "recorded workshop noise" in s.evaluation.false_wake_conditions
    assert s.logging.directory.name == "logs" and s.logging.save_debug_audio is False
    assert len(config.commands.commands) == 8 and config.tool_status.compartments["CHASSIS"].present == 8


def test_normalize_phrase():
    assert normalize_phrase("TRAC, Follow!") == "trac follow"


def mutate(data, fn):
    data = copy.deepcopy(data)
    fn(data)
    return data


BAD_SETTINGS = {
    "wrong sample rate": lambda d: d["audio"].update(sample_rate=44100),
    "block too small": lambda d: d["audio"].update(block_ms=5),
    "bad device type": lambda d: d["audio"].update(device=[1]),
    "empty device": lambda d: d["audio"].update(device="  "),
    "no wake phrases": lambda d: d["wake"].update(phrases=[]),
    "multi-word wake": lambda d: d["wake"].update(phrases=["hey trac"]),
    "negative cooldown": lambda d: d["wake"].update(cooldown_ms=-1),
    "huge preroll": lambda d: d["wake"].update(preroll_ms=60000),
    "float debounce": lambda d: d["wake"].update(debounce_ms=1.5),
    "bad partial flag": lambda d: d["wake"].update(use_partial_results="yes"),
    "zero timeout": lambda d: d["command"].update(timeout_s=0),
    "bad grammar flag": lambda d: d["command"].update(use_grammar=1),
    "bad target": lambda d: d["evaluation"].update(target_accuracy_percent=150),
    "short trial window": lambda d: d["evaluation"].update(trial_wake_window_s=0.5),
    "empty conditions": lambda d: d["evaluation"].update(false_wake_conditions=[]),
    "bad debug flag": lambda d: d["logging"].update(save_debug_audio="no"),
    "empty log dir": lambda d: d["logging"].update(directory=""),
}


@pytest.mark.parametrize("name", BAD_SETTINGS)
def test_invalid_settings_rejected(tmp_path, name):
    with pytest.raises(ConfigError):
        load_settings(write(tmp_path, mutate(SET, BAD_SETTINGS[name]), "settings.yaml"))


def test_device_may_be_an_index_or_a_name(tmp_path):
    assert load_settings(write(tmp_path, mutate(SET, lambda d: d["audio"].update(device=2)), "s.yaml")).audio.device == 2
    assert load_settings(write(tmp_path, mutate(SET, lambda d: d["audio"].update(device="USB")), "s.yaml")).audio.device == "USB"


def test_wake_phrases_are_normalized_and_deduplicated(tmp_path):
    s = load_settings(write(tmp_path, mutate(SET, lambda d: d["wake"].update(phrases=["TRAC", "Track!", "trac"])), "s.yaml"))
    assert s.wake.phrases == ("trac", "track")


BAD_COMMANDS = {
    "unknown intent": lambda d: d["commands"][0].update(intent="LAUNCH_ROCKET"),
    "duplicate intent": lambda d: d["commands"][1].update(intent="FOLLOW_REQUEST"),
    "missing intent": lambda d: d["commands"].pop(),
    "phrase shared by two intents": lambda d: d["commands"][1].update(accepted_variants=["follow"]),
    "command starts with wake word": lambda d: d["commands"][0].update(command_phrase="track follow"),
    "select without compartment": lambda d: d["commands"][2].pop("compartment"),
    "unknown compartment": lambda d: d["commands"][2].update(compartment="WARP_CORE"),
    "empty output": lambda d: d["commands"][0].update(simulated_output=" "),
    "empty phrase": lambda d: d["commands"][0].update(command_phrase="!!!"),
    "variants not a list": lambda d: d["commands"][0].update(accepted_variants="go"),
    "no timeout message": lambda d: d["messages"].update(timeout=""),
    "no reject message": lambda d: d["messages"].pop("not_recognized"),
    "no commands": lambda d: d.update(commands=[]),
}


@pytest.mark.parametrize("name", BAD_COMMANDS)
def test_invalid_commands_rejected(tmp_path, tool_status, name):
    path = write(tmp_path, mutate(CMD, BAD_COMMANDS[name]), "commands.yaml")
    with pytest.raises(ConfigError):
        load_command_set(path, tool_status, ("trac", "track"))


BAD_TOOLS = {
    "not simulation": lambda d: d.update(simulation_only=False),
    "present > total": lambda d: d["compartments"]["ENGINE"].update(present=11),
    "negative": lambda d: d["compartments"]["ENGINE"].update(present=-1),
    "float count": lambda d: d["compartments"]["ENGINE"].update(total=10.5),
    "no label": lambda d: d["compartments"]["ENGINE"].update(label=""),
    "no compartments": lambda d: d.update(compartments={}),
}


@pytest.mark.parametrize("name", BAD_TOOLS)
def test_invalid_tool_status_rejected(tmp_path, name):
    with pytest.raises(ConfigError):
        load_tool_status(write(tmp_path, mutate(TOOLS, BAD_TOOLS[name]), "tools.yaml"))


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError):
        load_all(tmp_path)
    bad = tmp_path / "x.yaml"
    bad.write_text("a: [unclosed")
    with pytest.raises(ConfigError):
        load_settings(bad)


def test_relative_paths_resolve_against_the_project_folder(settings):
    assert settings.model_path.is_absolute() and settings.model_path.name == "vosk-model-small-en-us-0.15"
    assert settings.logging.directory.is_absolute()


def test_overrides(config, tmp_path):
    cfg = config.with_overrides(model_path=tmp_path / "m", logs_dir=tmp_path / "l", device="USB")
    assert cfg.settings.model_path == tmp_path / "m" and cfg.settings.logging.directory == tmp_path / "l"
    assert cfg.settings.audio.device == "USB" and config.settings.audio.device is None
