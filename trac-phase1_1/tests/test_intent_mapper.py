import pytest

from src.event_models import Intent
from src.intent_mapper import IntentMapper, clean_command_transcript, command_words, split_wake_phrase

COMMANDS = [
    ("follow", Intent.FOLLOW_REQUEST), ("stop", Intent.SAFE_STOP_REQUEST),
    ("engine tools", Intent.SELECT_ENGINE_TOOLS), ("chassis tools", Intent.SELECT_CHASSIS_TOOLS),
    ("electrical tools", Intent.SELECT_ELECTRICAL_TOOLS), ("tool status", Intent.QUERY_TOOL_STATUS),
    ("cancel", Intent.CANCEL_PENDING_ACTION),
]


@pytest.fixture
def mapper(commands):
    return IntentMapper(commands)


@pytest.mark.parametrize("phrase,intent", COMMANDS)
def test_each_approved_command_maps_to_its_intent(mapper, phrase, intent):
    assert mapper.map(phrase) == intent
    assert mapper.map(phrase.upper() + "!") == intent


@pytest.mark.parametrize("phrase", [
    "", "   ", None, "hello world", "TRAC", "track follow", "trac stop",         # the wake word is NOT part of a command
    "follow me", "please stop", "stop engine", "engine", "tools", "status", "tool", "follow stop",
    "[unk]", "engine [unk] tools", "open the compartment", "chassis tool", "electric tools",
])
def test_unapproved_phrases_are_rejected(mapper, phrase):
    assert mapper.map(phrase) is None


def test_unknown_markers_at_the_edges_are_ignored_but_not_in_the_middle(mapper):
    assert mapper.map("[unk] follow") == Intent.FOLLOW_REQUEST
    assert mapper.map("[unk] [unk] tool status [unk]") == Intent.QUERY_TOOL_STATUS
    assert mapper.map("tool [unk] status") is None


def test_every_intent_is_reachable(commands):
    mapper = IntentMapper(commands)
    assert {mapper.map(s.command_phrase) for s in commands.commands} == set(Intent)


def test_clean_command_transcript_and_command_words():
    assert clean_command_transcript("[unk] stop [unk]") == "stop"
    assert clean_command_transcript("stop [unk] now") == "stop [unk] now"
    assert clean_command_transcript("[unk]") == "" and clean_command_transcript(None) == ""
    assert command_words("[unk] engine tools [unk]") == ("engine", "tools")


@pytest.mark.parametrize("text,wake,rest", [
    ("TRAC, engine tools", "trac", "engine tools"), ("Track stop", "track", "stop"),
    ("trac", "trac", ""), ("engine tools", None, "engine tools"), ("tractor stop", None, "tractor stop"),
])
def test_split_wake_phrase(text, wake, rest):
    assert split_wake_phrase(text, ("trac", "track")) == (wake, rest)
