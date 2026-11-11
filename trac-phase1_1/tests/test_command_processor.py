import pytest

from src.event_models import CommandEvent, CommandKind, Intent, SystemState

WAKES = ("trac", "track")


def test_accept_applies_the_state_and_builds_a_valid_event(processor):
    p = processor.accept("track", Intent.SELECT_ENGINE_TOOLS, "engine tools", "[unk] engine tools")
    assert p.kind == CommandKind.ACCEPTED and p.event.valid and p.event.wake_word == "track"
    assert p.event.simulated_action == SystemState.ACCESS_PENDING == p.snapshot.state
    assert p.transcript == "engine tools" and p.raw_transcript == "[unk] engine tools"


def test_reject_does_not_change_state_or_create_a_valid_event(processor):
    processor.accept("trac", Intent.FOLLOW_REQUEST, "follow")
    p = processor.reject("trac", "open doors")
    assert not p.event.valid and p.intent is None and p.kind == CommandKind.REJECTED
    assert p.snapshot.state == SystemState.FOLLOW_REQUESTED == processor.snapshot.state
    assert p.response_text == "Command not recognized. Please try again."


def test_timeout_is_a_non_valid_event_with_its_own_message(processor):
    p = processor.timeout("trac")
    assert p.kind == CommandKind.TIMEOUT and not p.event.valid and p.event.wake_word == "trac"
    assert p.response_text == "No command heard. Returning to wake-word listening."
    assert p.snapshot.state == SystemState.STANDBY


def test_finish_applies_the_engine_outcome(processor):
    ok = processor.finish("trac", CommandKind.ACCEPTED, "[unk] stop", Intent.SAFE_STOP_REQUEST)
    assert ok.transcript == "stop" and ok.snapshot.state == SystemState.PAUSED
    assert processor.finish("trac", CommandKind.REJECTED, "banana", None).intent is None
    assert processor.finish("trac", CommandKind.TIMEOUT, "", None).kind == CommandKind.TIMEOUT
    assert processor.snapshot.state == SystemState.PAUSED       # only the accepted one changed anything


@pytest.mark.parametrize("text,kind", [
    ("TRAC, follow", CommandKind.ACCEPTED), ("Track chassis tools", CommandKind.ACCEPTED),
    ("trac, dance", CommandKind.REJECTED), ("follow", CommandKind.REJECTED), ("tractor stop", CommandKind.REJECTED)])
def test_process_text_requires_a_wake_word(processor, text, kind):
    assert processor.process_text(text, WAKES).kind == kind


def test_every_event_follows_the_schema(processor):
    for p in (processor.process_text("TRAC, engine tools", WAKES), processor.process_text("track banana", WAKES),
              processor.timeout("trac")):
        CommandEvent.from_dict(p.event.to_dict())
