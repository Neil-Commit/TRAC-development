import pytest

from src.event_models import Intent, SystemState

SELECTIONS = [
    (Intent.SELECT_ENGINE_TOOLS, "ENGINE", "Engine Service compartment selected."),
    (Intent.SELECT_CHASSIS_TOOLS, "CHASSIS", "Chassis Service compartment selected."),
    (Intent.SELECT_ELECTRICAL_TOOLS, "ELECTRICAL", "Electrical Service compartment selected."),
]
BANNER = "Simulation only \u2014 no IR sensor data connected."


def test_initial_state_is_standby(state_manager):
    assert state_manager.snapshot.state == SystemState.STANDBY


def test_follow_requests_follow_with_required_text(state_manager):
    t = state_manager.apply(Intent.FOLLOW_REQUEST)
    assert t.snapshot.state == SystemState.FOLLOW_REQUESTED and t.snapshot.follow_requested
    assert t.response_text == "Follow mode requested. Phase 3 vision and safety validation required."


def test_stop_clears_active_follow_request(state_manager):
    state_manager.apply(Intent.FOLLOW_REQUEST)
    t = state_manager.apply(Intent.SAFE_STOP_REQUEST)
    assert t.snapshot.state == SystemState.PAUSED and t.snapshot.follow_requested is False
    assert t.response_text == "Zero-velocity command simulated."


def test_stop_from_standby_also_pauses(state_manager):
    assert state_manager.apply(Intent.SAFE_STOP_REQUEST).snapshot.state == SystemState.PAUSED


@pytest.mark.parametrize("intent,key,text", SELECTIONS)
def test_tool_selection_enters_access_pending(state_manager, intent, key, text):
    t = state_manager.apply(intent)
    assert t.snapshot.state == SystemState.ACCESS_PENDING
    assert t.snapshot.selected_compartment.key == key and t.response_text == text


def test_selection_replaces_earlier_selection_and_drops_follow(state_manager):
    state_manager.apply(Intent.FOLLOW_REQUEST)
    state_manager.apply(Intent.SELECT_ENGINE_TOOLS)
    snap = state_manager.apply(Intent.SELECT_CHASSIS_TOOLS).snapshot
    assert snap.selected_compartment.key == "CHASSIS" and not snap.follow_requested


@pytest.mark.parametrize("intent,key,text", SELECTIONS)
def test_cancel_clears_pending_selection_to_standby(state_manager, intent, key, text):
    state_manager.apply(intent)
    snap = state_manager.apply(Intent.CANCEL_PENDING_ACTION).snapshot
    assert snap.selected_compartment is None and snap.state == SystemState.STANDBY


def test_cancel_returns_to_paused_if_a_stop_was_requested(state_manager):
    state_manager.apply(Intent.SAFE_STOP_REQUEST)
    state_manager.apply(Intent.SELECT_ENGINE_TOOLS)
    snap = state_manager.apply(Intent.CANCEL_PENDING_ACTION).snapshot
    assert snap.selected_compartment is None and snap.state == SystemState.PAUSED


def test_new_follow_request_clears_the_stop_latch(state_manager):
    state_manager.apply(Intent.SAFE_STOP_REQUEST)
    state_manager.apply(Intent.FOLLOW_REQUEST)
    state_manager.apply(Intent.CANCEL_PENDING_ACTION)
    assert state_manager.snapshot.state == SystemState.STANDBY


def test_stop_abandons_pending_selection(state_manager):
    state_manager.apply(Intent.SELECT_ENGINE_TOOLS)
    snap = state_manager.apply(Intent.SAFE_STOP_REQUEST).snapshot
    assert snap.state == SystemState.PAUSED and snap.selected_compartment is None


def test_cancel_with_nothing_pending_is_harmless(state_manager):
    assert state_manager.apply(Intent.CANCEL_PENDING_ACTION).snapshot.state == SystemState.STANDBY


def test_tool_status_is_labelled_simulation_only_and_does_not_change_state(state_manager):
    state_manager.apply(Intent.FOLLOW_REQUEST)
    t = state_manager.apply(Intent.QUERY_TOOL_STATUS)
    assert t.snapshot.state == SystemState.FOLLOW_REQUESTED
    assert t.response_text.startswith(BANNER)


def test_tool_status_reports_the_selected_compartment_from_yaml(state_manager):
    state_manager.apply(Intent.SELECT_CHASSIS_TOOLS)
    t = state_manager.apply(Intent.QUERY_TOOL_STATUS)
    assert t.response_text == f"{BANNER} Chassis Tools \u2014 8 of 10 present."
    assert t.snapshot.state == SystemState.ACCESS_PENDING


def test_tool_status_without_selection_reports_all_compartments(state_manager):
    text = state_manager.apply(Intent.QUERY_TOOL_STATUS).response_text
    for part in ("Engine Tools \u2014 7 of 10", "Chassis Tools \u2014 8 of 10", "Electrical Tools \u2014 10 of 10"):
        assert part in text


def test_reset_returns_to_standby(state_manager):
    state_manager.apply(Intent.SAFE_STOP_REQUEST)
    assert state_manager.reset().state == SystemState.STANDBY


def test_close_request_clears_selection_without_rearming(state_manager):
    state_manager.apply(Intent.SAFE_STOP_REQUEST)
    state_manager.apply(Intent.SELECT_ENGINE_TOOLS)
    result = state_manager.apply(Intent.CLOSE_COMPARTMENT)
    assert result.snapshot.selected_compartment is None
    assert not result.snapshot.follow_requested and result.snapshot.stop_latched
    assert "requested" in result.response_text
