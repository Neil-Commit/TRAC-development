import json
import wave
import zipfile

import pytest

import app
from src.command_processor import CommandProcessor
from src.listening_engine import EngineConfig, ListeningEngine
from scripts.download_model import MODEL_NAME, download_and_extract
from fakes import FakeCommand, FakeWake, say_chunk, silence, wake_chunk


def test_text_mode_prints_events_with_the_wake_word_and_no_hardware(capsys):
    assert app.main(["--text", "TRAC, follow", "--text", "Track, stop", "--text", "trac, dance", "--text", "stop"]) == 0
    out = capsys.readouterr().out
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    assert [(e["wake_word"], e["simulated_action"], e["valid"]) for e in events] == [
        ("trac", "FOLLOW_REQUESTED", True), ("track", "PAUSED", True), ("trac", None, False), ("trac", None, False)]


def test_bad_config_dir_exits_with_code_2(tmp_path, capsys):
    assert app.main(["--config-dir", str(tmp_path), "--text", "x"]) == 2
    assert "Configuration error" in capsys.readouterr().err


def test_check_model_reports_missing_model(tmp_path, capsys):
    pytest.importorskip("vosk")
    assert app.main(["--check-model", "--model", str(tmp_path / "nope")]) == 1
    assert "PROBLEM" in capsys.readouterr().err


def test_list_devices_without_audio_hardware_is_graceful(capsys):
    assert app.main(["--list-devices"]) in (0, 1)


def make_engine(cfg, processor):
    return ListeningEngine(EngineConfig.from_settings(cfg.settings), FakeWake(), FakeCommand(), processor.mapper.map)


def test_replay_runs_audio_through_both_stages(config):
    processor = CommandProcessor(config.commands, config.tool_status)
    engine = make_engine(config, processor)
    pcm = b"".join([silence()] * 5 + [wake_chunk("track")] + [silence()] * 2 + [say_chunk("engine tools")])
    text = "\n".join(app.replay(pcm, engine, processor))
    assert 'WAKE DETECTED: "track"' in text and "COMMAND_ACCEPTED" in text and "ACCESS_PENDING" in text
    assert '"wake_word": "track"' in text and "Engine Service compartment selected." in text


def test_replay_reports_a_timeout_when_no_command_follows(config):
    processor = CommandProcessor(config.commands, config.tool_status)
    text = "\n".join(app.replay(b"".join([wake_chunk("trac")]), make_engine(config, processor), processor))
    assert "COMMAND_TIMEOUT" in text and "No command heard" in text


def test_replay_without_a_wake_word(config):
    processor = CommandProcessor(config.commands, config.tool_status)
    assert app.replay(b"".join([silence()] * 10), make_engine(config, processor), processor) == [
        "No wake word detected in this audio."]


def write_wav(path, pcm, rate=16000, channels=1):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def test_wav_command_uses_the_engine_and_prints_the_result(tmp_path, monkeypatch, capsys):
    path = tmp_path / "ok.wav"
    write_wav(path, b"".join([silence()] * 3 + [wake_chunk("trac"), say_chunk("follow")]))
    monkeypatch.setattr(app, "build_engine", make_engine)
    assert app.main(["--wav", str(path)]) == 0
    out = capsys.readouterr().out
    assert "WAKE DETECTED" in out and "FOLLOW_REQUESTED" in out and "Phase 3 vision and safety validation required." in out


def test_wav_with_wrong_format_is_refused(tmp_path, capsys):
    path = tmp_path / "bad.wav"
    write_wav(path, b"\0" * 400, rate=44100, channels=2)
    assert app.main(["--wav", str(path)]) == 2
    assert "16 kHz" in capsys.readouterr().err


def test_wav_missing_model_is_reported(tmp_path, capsys):
    pytest.importorskip("vosk")
    path = tmp_path / "ok.wav"
    write_wav(path, b"\0" * 3200)
    assert app.main(["--wav", str(path), "--model", str(tmp_path / "nope")]) == 1
    assert "Recognizer error" in capsys.readouterr().err


def make_zip(path, names):
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            zf.writestr(name, "x")


def test_download_helper_extracts_the_model(tmp_path):
    archive = tmp_path / "m.zip"
    make_zip(archive, [f"{MODEL_NAME}/am/final.mdl", f"{MODEL_NAME}/graph/words.txt"])
    target = download_and_extract(archive.as_uri(), tmp_path / "models")
    assert (target / "am" / "final.mdl").exists()
    assert download_and_extract("file:///does/not/exist.zip", tmp_path / "models") == target


def test_download_helper_rejects_archives_that_escape_the_folder(tmp_path):
    archive = tmp_path / "evil.zip"
    make_zip(archive, ["../evil.txt"])
    with pytest.raises(RuntimeError, match="Unsafe"):
        download_and_extract(archive.as_uri(), tmp_path / "models")
    assert not (tmp_path / "evil.txt").exists()


def test_download_helper_rejects_wrong_archive_layout(tmp_path):
    archive = tmp_path / "wrong.zip"
    make_zip(archive, ["something-else/readme.txt"])
    with pytest.raises(RuntimeError, match="expected"):
        download_and_extract(archive.as_uri(), tmp_path / "models")
