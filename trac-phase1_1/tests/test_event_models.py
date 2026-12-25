import json
from datetime import datetime

import pytest

from src.event_models import (CONTRACT_FIELDS, CommandEvent, Intent, ListeningState, SystemState, Tone,
                              tone_for_event, tone_for_listening, tone_for_state)

TS = "2026-11-08T14:03:22.418+08:00"


def test_intent_ids_match_the_specification():
    assert [i.value for i in Intent] == [
        "FOLLOW_REQUEST", "SAFE_STOP_REQUEST", "SELECT_ENGINE_TOOLS", "SELECT_CHASSIS_TOOLS",
        "SELECT_ELECTRICAL_TOOLS", "QUERY_TOOL_STATUS", "CANCEL_PENDING_ACTION", "CLOSE_COMPARTMENT"]


def test_simulated_and_listening_states_match_the_specification():
    assert {s.value for s in SystemState} == {"STANDBY", "FOLLOW_REQUESTED", "PAUSED", "ACCESS_PENDING"}
    assert [s.value for s in ListeningState] == [
        "IDLE_LISTENING", "WAKE_DETECTED", "COMMAND_LISTENING", "COMMAND_ACCEPTED", "COMMAND_REJECTED", "COMMAND_TIMEOUT"]


def test_valid_event_matches_the_contract_example():
    ev = CommandEvent.accepted("trac", Intent.SELECT_CHASSIS_TOOLS, SystemState.ACCESS_PENDING, TS)
    assert ev.to_dict() == {"source": "voice", "wake_word": "trac", "intent": "SELECT_CHASSIS_TOOLS", "valid": True,
                            "timestamp": TS, "simulated_action": "ACCESS_PENDING"}
    assert tuple(ev.to_dict()) == CONTRACT_FIELDS


def test_rejected_event_keeps_the_wake_word_but_has_null_intent_and_action():
    d = CommandEvent.rejected("track", TS).to_dict()
    assert d["valid"] is False and d["intent"] is None and d["simulated_action"] is None
    assert d["wake_word"] == "track" and d["source"] == "voice"


def test_generated_timestamp_is_iso8601_with_offset():
    ev = CommandEvent.accepted("trac", Intent.FOLLOW_REQUEST, SystemState.FOLLOW_REQUESTED)
    assert datetime.fromisoformat(ev.timestamp).tzinfo is not None


@pytest.mark.parametrize("make", [
    lambda: CommandEvent.accepted("trac", Intent.SAFE_STOP_REQUEST, SystemState.PAUSED, TS),
    lambda: CommandEvent.rejected("track", TS),
])
def test_json_round_trip(make):
    ev = make()
    assert CommandEvent.from_dict(json.loads(ev.to_json())) == ev


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("wake_word"), lambda d: d.pop("timestamp"), lambda d: d.update(extra="x"),
    lambda d: d.update(source="vision"), lambda d: d.update(valid="yes"),
    lambda d: d.update(intent="OPEN_ALL_DOORS"), lambda d: d.update(simulated_action="EXPLODING"),
    lambda d: d.update(timestamp="yesterday"), lambda d: d.update(valid=False), lambda d: d.update(intent=None),
    lambda d: d.update(wake_word=""), lambda d: d.update(wake_word="Hey TRAC"), lambda d: d.update(wake_word=None),
])
def test_malformed_events_are_rejected(mutate):
    data = CommandEvent.accepted("trac", Intent.FOLLOW_REQUEST, SystemState.FOLLOW_REQUESTED, TS).to_dict()
    mutate(data)
    with pytest.raises(ValueError):
        CommandEvent.from_dict(data)


@pytest.mark.parametrize("state,tone", [
    (SystemState.STANDBY, Tone.GRAY), (SystemState.FOLLOW_REQUESTED, Tone.YELLOW),
    (SystemState.ACCESS_PENDING, Tone.YELLOW), (SystemState.PAUSED, Tone.RED)])
def test_robot_state_colours(state, tone):
    assert tone_for_state(state) == tone


def test_event_colours():
    assert tone_for_event(CommandEvent.rejected("trac", TS)) == Tone.RED
    assert tone_for_event(CommandEvent.accepted("trac", Intent.SAFE_STOP_REQUEST, SystemState.PAUSED, TS)) == Tone.RED
    assert tone_for_event(CommandEvent.accepted("trac", Intent.FOLLOW_REQUEST, SystemState.FOLLOW_REQUESTED, TS)) == Tone.GREEN


@pytest.mark.parametrize("state,intent,tone", [
    (ListeningState.IDLE_LISTENING, None, Tone.BLUE), (ListeningState.WAKE_DETECTED, None, Tone.YELLOW),
    (ListeningState.COMMAND_LISTENING, None, Tone.YELLOW),
    (ListeningState.COMMAND_ACCEPTED, Intent.FOLLOW_REQUEST, Tone.GREEN),
    (ListeningState.COMMAND_ACCEPTED, Intent.SAFE_STOP_REQUEST, Tone.RED),
    (ListeningState.COMMAND_REJECTED, None, Tone.RED), (ListeningState.COMMAND_TIMEOUT, None, Tone.RED)])
def test_listening_colours_follow_the_specification(state, intent, tone):
    assert tone_for_listening(state, intent) == tone
