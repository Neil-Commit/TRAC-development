"""Wake-word flow: state transitions, timeout, cooldown, debounce, pre-roll (scripted fake recognizers)."""

import pytest

from src.event_models import CommandKind, Intent, ListeningState as L
from src.intent_mapper import IntentMapper
from src.listening_engine import (CommandFinished, EngineConfig, ListeningEngine, PreRollBuffer, StateChanged,
                                  WakeDetected, WakeGate)
from fakes import FakeCommand, FakeWake, silence, say_chunk, wake_chunk, chunk


@pytest.fixture
def rig(commands):
    def build(**overrides):
        cfg = EngineConfig(**{**dict(preroll_ms=500, command_timeout_s=4.0, debounce_ms=800, cooldown_ms=1500), **overrides})
        wake, cmd = FakeWake(), FakeCommand()
        return ListeningEngine(cfg, wake, cmd, IntentMapper(commands).map), wake, cmd
    return build


def feed(engine, blocks):
    events = []
    for b in blocks:
        events += engine.process_audio(b)
    return events


def states(events):
    return [e.state for e in events if isinstance(e, StateChanged)]


def finished(events):
    return [e for e in events if isinstance(e, CommandFinished)]


def test_idle_silence_causes_no_events(rig):
    engine, wake, _ = rig()
    assert feed(engine, [silence()] * 30) == []
    assert engine.state == L.IDLE_LISTENING and engine.audio_time == pytest.approx(3.0)


def test_full_flow_wake_then_command_then_back_to_idle(rig):
    engine, _, cmd = rig()
    feed(engine, [silence()] * 5)
    ev = feed(engine, [wake_chunk("trac")])
    assert [type(e).__name__ for e in ev] == ["WakeDetected", "StateChanged", "StateChanged"]
    assert ev[0].word == "trac"
    assert states(ev) == [L.WAKE_DETECTED, L.COMMAND_LISTENING] and engine.state == L.COMMAND_LISTENING

    ev = feed(engine, [silence()] * 3 + [say_chunk("engine tools")])
    assert states(ev) == [L.COMMAND_ACCEPTED, L.IDLE_LISTENING]
    (done,) = finished(ev)
    assert done.kind == CommandKind.ACCEPTED and done.intent == Intent.SELECT_ENGINE_TOOLS
    assert done.wake_word == "trac" and engine.state == L.IDLE_LISTENING


def test_track_alias_is_reported_as_heard(rig):
    engine, _, _ = rig()
    ev = feed(engine, [wake_chunk("track"), say_chunk("stop")])
    assert [e for e in ev if isinstance(e, WakeDetected)][0].word == "track"
    assert finished(ev)[0].wake_word == "track" and finished(ev)[0].intent == Intent.SAFE_STOP_REQUEST


@pytest.mark.parametrize("text", ["stop engine", "open the door", "[unk] stop [unk] tools"])
def test_unapproved_command_is_rejected(rig, text):
    engine, _, _ = rig()
    ev = feed(engine, [wake_chunk(), say_chunk(text)])
    (done,) = finished(ev)
    assert done.kind == CommandKind.REJECTED and done.intent is None
    assert states(ev)[-2:] == [L.COMMAND_REJECTED, L.IDLE_LISTENING]


def test_leading_and_trailing_unknown_markers_are_ignored(rig):
    engine, _, _ = rig()
    ev = feed(engine, [wake_chunk(), say_chunk("[unk] chassis tools [unk]")])
    assert finished(ev)[0].intent == Intent.SELECT_CHASSIS_TOOLS


def test_unknown_only_segment_keeps_listening_until_the_real_command(rig):
    engine, _, _ = rig()
    feed(engine, [wake_chunk()])
    assert feed(engine, [say_chunk("[unk]"), say_chunk("")]) == []        # the wake word's own tail
    assert engine.state == L.COMMAND_LISTENING
    ev = feed(engine, [say_chunk("tool status")])
    assert finished(ev)[0].intent == Intent.QUERY_TOOL_STATUS


# ---------------------------------------------------------------------------- timeout
def test_timeout_after_configured_seconds_with_no_command(rig):
    engine, _, cmd = rig(command_timeout_s=4.0)
    feed(engine, [wake_chunk()])
    assert engine.command_remaining_s == pytest.approx(4.0)
    ev = feed(engine, [silence()] * 38)                    # 3.8 s: still waiting
    assert ev == [] and engine.command_remaining_s == pytest.approx(0.2)
    ev = feed(engine, [silence()] * 2)                     # reaches 4.0 s
    (done,) = finished(ev)
    assert done.kind == CommandKind.TIMEOUT and done.raw_transcript == "" and done.intent is None
    assert states(ev) == [L.COMMAND_TIMEOUT, L.IDLE_LISTENING] and cmd.flushed == 1


@pytest.mark.parametrize("timeout_s", [1.0, 2.5])
def test_timeout_is_configurable(rig, timeout_s):
    engine, _, _ = rig(command_timeout_s=timeout_s)
    feed(engine, [wake_chunk()])
    ev = feed(engine, [silence()] * int(timeout_s * 10))
    assert finished(ev)[0].kind == CommandKind.TIMEOUT


def test_speech_in_progress_at_the_deadline_is_still_accepted(rig):
    engine, _, cmd = rig(command_timeout_s=1.0)
    cmd.flush_text = "follow"
    feed(engine, [wake_chunk()])
    ev = feed(engine, [silence()] * 10)
    (done,) = finished(ev)
    assert done.kind == CommandKind.ACCEPTED and done.intent == Intent.FOLLOW_REQUEST


def test_flush_with_only_unknown_sound_is_a_timeout(rig):
    engine, _, cmd = rig(command_timeout_s=1.0)
    cmd.flush_text = "[unk]"
    feed(engine, [wake_chunk()])
    assert finished(feed(engine, [silence()] * 10))[0].kind == CommandKind.TIMEOUT


def test_wake_not_processed_during_command_listening(rig):
    engine, wake, _ = rig()
    feed(engine, [wake_chunk()])
    fed_before = wake.fed
    feed(engine, [wake_chunk(), silence()])
    assert wake.fed == fed_before and engine.state == L.COMMAND_LISTENING


# --------------------------------------------------------------------------- cooldown
def test_cooldown_blocks_wake_after_an_interaction_then_expires(rig):
    engine, wake, _ = rig(cooldown_ms=1500, debounce_ms=0)
    feed(engine, [wake_chunk(), say_chunk("stop")])
    assert engine.cooldown_remaining_s == pytest.approx(1.5)

    assert feed(engine, [wake_chunk()] * 10) == []          # 1.0 s of "TRAC" shouts: all ignored
    assert engine.state == L.IDLE_LISTENING
    assert wake.fed == 1                                    # the wake stage was not even fed

    feed(engine, [silence()] * 5)                           # cooldown ends
    assert engine.cooldown_remaining_s == 0.0
    ev = feed(engine, [wake_chunk()])
    assert any(isinstance(e, WakeDetected) for e in ev)


def test_wake_recognizer_is_reset_when_listening_resumes(rig):
    engine, wake, _ = rig(cooldown_ms=500)
    resets_after_first = None
    feed(engine, [silence()])
    resets_after_first = wake.resets
    feed(engine, [wake_chunk(), say_chunk("stop")])
    feed(engine, [silence()] * 5)                           # cooldown (0.5 s) elapses
    feed(engine, [silence()])                               # first block after cooldown
    assert wake.resets == resets_after_first + 1


def test_cooldown_applies_after_timeout_and_rejection_too(rig):
    engine, _, _ = rig(command_timeout_s=1.0, cooldown_ms=1000)
    feed(engine, [wake_chunk()] + [silence()] * 10)
    assert engine.cooldown_remaining_s > 0
    engine2, _, _ = rig(cooldown_ms=1000)
    feed(engine2, [wake_chunk(), say_chunk("banana")])
    assert engine2.cooldown_remaining_s > 0


def test_zero_cooldown_allows_immediate_retrigger(rig):
    engine, _, _ = rig(cooldown_ms=0, debounce_ms=0)
    feed(engine, [wake_chunk(), say_chunk("stop")])
    assert any(isinstance(e, WakeDetected) for e in feed(engine, [wake_chunk()]))


# ---------------------------------------------------------------------------- gate
def test_gate_debounce_ignores_repeat_wake_hits():
    gate = WakeGate(debounce_s=0.8, cooldown_s=0.0)
    assert gate.accept_wake(10.0)
    assert not gate.accept_wake(10.5)
    assert not gate.accept_wake(10.79)
    assert gate.accept_wake(10.8)


def test_gate_cooldown_window():
    gate = WakeGate(debounce_s=0.0, cooldown_s=1.5)
    assert not gate.in_cooldown(0.0)
    gate.start_cooldown(5.0)
    assert gate.in_cooldown(6.49) and not gate.in_cooldown(6.5)
    assert not gate.accept_wake(6.0) and gate.accept_wake(6.5)
    assert gate.cooldown_remaining(5.5) == pytest.approx(1.0)


def test_gate_reset():
    gate = WakeGate(0.8, 1.5)
    gate.accept_wake(1.0)
    gate.start_cooldown(1.0)
    gate.reset()
    assert gate.accept_wake(1.1)


# ---------------------------------------------------------------------------- pre-roll
def test_preroll_buffer_keeps_only_the_most_recent_audio():
    buf = PreRollBuffer(max_bytes=10)
    buf.append(b"aaaa")
    buf.append(b"bbbb")
    buf.append(b"cccc")
    assert buf.get() == b"aabbbbcccc"          # 10 bytes, oldest sample-aligned part trimmed
    buf.append(b"dd")
    assert len(buf.get()) == 10 and buf.get().endswith(b"ccccdd")
    buf.clear()
    assert buf.get() == b""


def test_preroll_zero_keeps_nothing():
    buf = PreRollBuffer(0)
    buf.append(b"abcd")
    assert buf.get() == b""


def test_command_stage_receives_the_audio_from_before_the_wake_detection(rig):
    engine, _, cmd = rig(preroll_ms=500)
    marker_blocks = [chunk(f"B{i}".encode()) for i in range(8)]       # 800 ms of earlier audio
    feed(engine, marker_blocks)
    feed(engine, [wake_chunk()])
    first = cmd.fed[0]
    assert len(first) == 16000                                         # exactly 500 ms (16 kHz * 2 B * 0.5 s)
    assert first.endswith(wake_chunk()[-100:])                         # ends with the wake block itself
    assert b"B5" in first and b"B7" in first and b"B2" not in first    # last 4 blocks + the wake block


def test_preroll_shorter_than_history_is_not_padded(rig):
    engine, _, cmd = rig(preroll_ms=500)
    feed(engine, [wake_chunk()])
    assert len(cmd.fed[0]) == 3200


def test_preroll_can_be_disabled(rig):
    engine, _, cmd = rig(preroll_ms=0)
    feed(engine, [silence()] * 6)
    feed(engine, [wake_chunk()])
    assert cmd.fed == []                                               # nothing replayed to the command stage


# ------------------------------------------------------------------------ other
def test_command_stage_can_be_disabled_for_false_wake_tests(rig):
    engine, _, cmd = rig(cooldown_ms=1000)
    engine.command_stage_enabled = False
    ev = feed(engine, [wake_chunk()])
    assert [type(e).__name__ for e in ev] == ["WakeDetected", "StateChanged", "StateChanged"]
    assert states(ev) == [L.WAKE_DETECTED, L.IDLE_LISTENING]
    assert cmd.started == 0 and engine.cooldown_remaining_s == pytest.approx(1.0)


def test_reset_returns_to_idle_mid_interaction(rig):
    engine, wake, _ = rig()
    feed(engine, [wake_chunk()])
    engine.reset()
    assert engine.state == L.IDLE_LISTENING and engine.audio_time == 0.0 and engine.cooldown_remaining_s == 0.0
    assert any(isinstance(e, WakeDetected) for e in feed(engine, [wake_chunk()]))


def test_audio_time_follows_samples_not_block_size(rig):
    engine, _, _ = rig()
    feed(engine, [silence(50), silence(250), silence(100)])
    assert engine.audio_time == pytest.approx(0.4)


def test_command_audio_is_only_kept_when_debug_audio_is_enabled(rig):
    off, _, _ = rig()
    assert finished(feed(off, [wake_chunk(), say_chunk("stop")]))[0].audio is None
    on, _, _ = rig(keep_command_audio=True)
    done = finished(feed(on, [silence(), wake_chunk(), silence(), say_chunk("stop")]))[0]
    assert done.audio is not None and len(done.audio) == 3200 * 2 + 3200 * 2   # preroll(2 blocks) + 2 live blocks
