import pytest

from src.audio_input import MicStatus
from src.event_models import Intent, ListeningState as L, Tone
from src.presentation import HeldResult, listening_view, wake_label

BASE = dict(model_ready=True, mic_status=MicStatus.CONNECTED, state=L.IDLE_LISTENING, wake_word="",
            command_remaining_s=0.0, cooldown_remaining_s=0.0)


def view(**over):
    return listening_view(**{**BASE, **over})


def test_wake_labels():
    assert wake_label("trac") == "TRAC" and wake_label("track") == "Track"


def test_idle_listening_is_blue_and_names_both_wake_words():
    v = view()
    assert v.tone == Tone.BLUE and "TRAC" in v.text and "Track" in v.text and "IDLE_LISTENING" in v.text


def test_wake_detected_is_yellow_with_the_countdown_and_the_word_heard():
    v = view(state=L.COMMAND_LISTENING, wake_word="track", command_remaining_s=3.2)
    assert v.tone == Tone.YELLOW and "Track" in v.text and "3.2" in v.text
    assert view(state=L.WAKE_DETECTED, wake_word="trac").tone == Tone.YELLOW


def test_cooldown_is_gray_standby():
    v = view(cooldown_remaining_s=1.2)
    assert v.tone == Tone.GRAY and "cooldown" in v.text


@pytest.mark.parametrize("state,intent,tone", [
    (L.COMMAND_ACCEPTED, Intent.FOLLOW_REQUEST, Tone.GREEN), (L.COMMAND_ACCEPTED, Intent.SAFE_STOP_REQUEST, Tone.RED),
    (L.COMMAND_REJECTED, None, Tone.RED), (L.COMMAND_TIMEOUT, None, Tone.RED)])
def test_held_results_use_green_and_red(state, intent, tone):
    v = view(held=HeldResult(state, intent, "detail"))
    assert v.tone == tone and state.value in v.text and "detail" in v.text


def test_unavailable_microphone_or_model_is_gray_and_wins_over_everything():
    for over in (dict(mic_status=MicStatus.DISCONNECTED), dict(mic_status=MicStatus.NO_DEVICE),
                 dict(mic_status=MicStatus.ERROR), dict(model_ready=False)):
        v = view(state=L.COMMAND_LISTENING, held=HeldResult(L.COMMAND_ACCEPTED, None, "x"), **over)
        assert v.tone == Tone.GRAY and "NOT LISTENING" in v.text
