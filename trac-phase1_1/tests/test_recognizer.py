import dataclasses
import json
import sys
import types

import pytest

from src.event_models import Intent
from src.recognizer import (RecognizerError, VoskBackend, VoskCommandRecognizer, VoskWakeRecognizer,
                            load_model_vocabulary, plan_command_grammar, plan_wake_grammar)


def test_wake_grammar_drops_words_the_model_does_not_know():
    assert plan_wake_grammar(["trac", "track"], {"track"}).phrases == ["track"]
    assert plan_wake_grammar(["trac", "track"], {"track"}).dropped == ["trac"]
    assert plan_wake_grammar(["trac", "track"], None).phrases == ["trac", "track"]
    assert plan_wake_grammar(["trac"], {"track"}).phrases == []


def test_command_grammar_reports_uncovered_intents(commands):
    words = {w for p in commands.accepted_phrases() for w in p.split()}
    full = plan_command_grammar(commands, words)
    assert full.phrases == list(commands.accepted_phrases()) and not full.dropped and not full.uncovered_intents
    partial = plan_command_grammar(commands, words - {"chassis"})
    assert partial.uncovered_intents == [Intent.SELECT_CHASSIS_TOOLS] and "chassis tools" in partial.dropped


def test_vocabulary_file_is_read(tmp_path):
    (tmp_path / "graph").mkdir()
    (tmp_path / "graph" / "words.txt").write_text("<eps> 0\nfollow 1\ntrack 2\n")
    assert load_model_vocabulary(tmp_path) == {"<eps>", "follow", "track"}
    assert load_model_vocabulary(tmp_path / "nothing") is None


class FakeKaldi:
    instances = []

    def __init__(self, model, rate, grammar=None):
        self.rate, self.grammar, self.resets = rate, grammar, 0
        self.accept, self.result, self.partial, self.final = False, "", "", ""
        FakeKaldi.instances.append(self)

    def Reset(self):
        self.resets += 1

    def AcceptWaveform(self, data):
        return self.accept

    def Result(self):
        return json.dumps({"text": self.result})

    def PartialResult(self):
        return json.dumps({"partial": self.partial})

    def FinalResult(self):
        return json.dumps({"text": self.final})


@pytest.fixture
def vosk(monkeypatch):
    FakeKaldi.instances = []
    mod = types.SimpleNamespace(SetLogLevel=lambda n: None, Model=lambda path: object(), KaldiRecognizer=FakeKaldi)
    monkeypatch.setitem(sys.modules, "vosk", mod)
    return mod


def model_dir(tmp_path, words):
    for sub in ("am", "conf", "graph"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "graph" / "words.txt").write_text("\n".join(f"{w} {i}" for i, w in enumerate(sorted(words))))
    return tmp_path


def all_words(commands):
    return {w for p in commands.accepted_phrases() for w in p.split()} | {"track", "trac"}


# ------------------------------------------------------------------------- wake stage
def test_wake_stage_uses_a_restricted_grammar(vosk):
    VoskWakeRecognizer(vosk, object(), 16000, ["trac", "track"], True)
    assert json.loads(FakeKaldi.instances[0].grammar) == ["trac", "track", "[unk]"]


@pytest.mark.parametrize("partial,expected", [("track", "track"), ("[unk] trac", "trac"), ("", None),
                                              ("[unk]", None), ("tracked", None), ("tractor stop", None)])
def test_wake_stage_finds_the_wake_word_in_partial_results(vosk, partial, expected):
    rec = VoskWakeRecognizer(vosk, object(), 16000, ["trac", "track"], use_partial=True)
    FakeKaldi.instances[0].partial = partial
    assert rec.feed(b"x") == expected


def test_wake_stage_can_ignore_partials_and_wait_for_the_final_result(vosk):
    rec = VoskWakeRecognizer(vosk, object(), 16000, ["trac", "track"], use_partial=False)
    k = FakeKaldi.instances[0]
    k.partial = "track"
    assert rec.feed(b"x") is None
    k.accept, k.result = True, "[unk] track"
    assert rec.feed(b"x") == "track"


def test_wake_stage_reset_resets_vosk(vosk):
    rec = VoskWakeRecognizer(vosk, object(), 16000, ["track"], True)
    rec.reset()
    assert FakeKaldi.instances[0].resets == 1


# ---------------------------------------------------------------------- command stage
def test_command_stage_uses_only_the_approved_phrases(vosk, commands):
    VoskCommandRecognizer(vosk, object(), 16000, commands.accepted_phrases(), True)
    grammar = json.loads(FakeKaldi.instances[0].grammar)
    assert grammar == list(commands.accepted_phrases()) + ["[unk]"]
    assert not any("trac" in p for p in grammar)


def test_command_stage_free_recognition_when_grammar_disabled(vosk, commands):
    VoskCommandRecognizer(vosk, object(), 16000, commands.accepted_phrases(), False)
    assert FakeKaldi.instances[0].grammar is None


def test_command_stage_returns_text_only_at_an_endpoint(vosk, commands):
    rec = VoskCommandRecognizer(vosk, object(), 16000, commands.accepted_phrases(), True)
    k = FakeKaldi.instances[0]
    rec.start()
    assert k.resets == 1 and rec.feed(b"x") is None
    k.accept, k.result = True, " engine tools "
    assert rec.feed(b"x") == "engine tools"
    k.final = "stop"
    assert rec.flush() == "stop"


# -------------------------------------------------------------------------- backend
def test_backend_builds_both_stages_and_warns_about_trac_missing_from_the_vocabulary(vosk, settings, commands, tmp_path):
    backend = VoskBackend(model_dir(tmp_path, all_words(commands) - {"trac"}), settings, commands)
    assert backend.wake_plan.phrases == ["track"] and any("trac" in w for w in backend.warnings)
    assert json.loads(FakeKaldi.instances[0].grammar) == ["track", "[unk]"]
    assert json.loads(FakeKaldi.instances[1].grammar)[-1] == "[unk]"
    assert FakeKaldi.instances[0].rate == 16000


def test_backend_with_full_vocabulary_has_no_warnings(vosk, settings, commands, tmp_path):
    backend = VoskBackend(model_dir(tmp_path, all_words(commands)), settings, commands)
    assert backend.wake_plan.phrases == ["trac", "track"] and backend.warnings == []


def test_backend_respects_the_partial_and_grammar_settings(vosk, settings, commands, tmp_path):
    s = dataclasses.replace(settings, wake=dataclasses.replace(settings.wake, use_partial_results=False),
                            command=dataclasses.replace(settings.command, use_grammar=False))
    backend = VoskBackend(model_dir(tmp_path, all_words(commands)), s, commands)
    assert FakeKaldi.instances[1].grammar is None
    FakeKaldi.instances[0].partial = "track"
    assert backend.wake.feed(b"x") is None


def test_backend_fails_clearly_when_no_wake_word_is_known(vosk, settings, commands, tmp_path):
    with pytest.raises(RecognizerError, match="wake words"):
        VoskBackend(model_dir(tmp_path, all_words(commands) - {"trac", "track"}), settings, commands)


def test_backend_fails_clearly_when_a_command_cannot_be_spoken(vosk, settings, commands, tmp_path):
    with pytest.raises(RecognizerError, match="No speakable phrase"):
        VoskBackend(model_dir(tmp_path, all_words(commands) - {"cancel"}), settings, commands)


def test_missing_model_folder_gives_actionable_error(vosk, settings, commands, tmp_path):
    with pytest.raises(RecognizerError) as err:
        VoskBackend(tmp_path / "no-model", settings, commands)
    assert "alphacephei.com/vosk/models" in str(err.value) and "download_model.py" in str(err.value)


def test_missing_vosk_package_gives_actionable_error(monkeypatch, settings, commands, tmp_path):
    monkeypatch.setitem(sys.modules, "vosk", None)
    with pytest.raises(RecognizerError, match="pip install"):
        VoskBackend(tmp_path, settings, commands)
