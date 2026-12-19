"""Dashboard smoke test with fake audio + recognizers. Skipped when Tk or a display is unavailable."""

import time

import pytest

tk = pytest.importorskip("tkinter")

import src.ui as ui_module
from src.audio_input import list_input_devices
from src.ui import COLORS, Dashboard
from src.event_models import Tone
from fakes import say_chunk, silence, wake_chunk
from rig import Rig, next_update


def wait(dash, condition, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        dash.root.update()
        dash.poll_once()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"no display available: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def ui(config, tmp_path, monkeypatch, tk_root):
    root = tk.Toplevel(tk_root)
    rig = Rig(config, tmp_path, wake_overrides={"cooldown_ms": 0, "debounce_ms": 0})
    monkeypatch.setattr(ui_module, "list_input_devices", lambda: list_input_devices(rig.sd))
    monkeypatch.setattr(ui_module, "reinitialize_audio_backend", lambda: None)
    dash = Dashboard(root, rig.controller, rig.cfg)
    try:
        rig.controller.start()
        wait(dash, lambda: rig.controller.model_ready and root.winfo_ismapped())
        dash.rig = rig
        yield dash
    finally:
        # Each window owns timers and an application-wide Return binding.
        for timer in root.tk.splitlist(root.tk.call("after", "info")):
            root.after_cancel(timer)
        root.unbind_all("<Return>")
        dash.close()


def bg(widget):
    return widget.cget("bg")


def say(dash, wake, text):
    dash.rig.push(wake_chunk(wake))
    wait(dash, lambda: "WAKE WORD DETECTED" in dash.listen_chip.cget("text"))
    dash.rig.push(say_chunk(text))
    wait(dash, lambda: dash.time_var.get().endswith("ms"))


def all_widget_texts(widget):
    texts = []
    for child in widget.winfo_children():
        try:
            texts.append(str(child.cget("text")))
        except tk.TclError:
            pass
        texts += all_widget_texts(child)
    return texts


def test_no_push_to_talk_in_the_interface(ui):
    texts = " ".join(all_widget_texts(ui.root)).lower()
    assert "hold to talk" not in texts and "push" not in texts
    assert not hasattr(ui, "talk_btn") and not ui.root.bind_all("<KeyPress-space>")


def test_devices_listed_and_microphone_connected_and_idle_listening_is_blue(ui):
    assert len(ui.device_box["values"]) == 2 and "Built-in Mic" in ui.device_box.get()
    ui._tick_mic()
    assert "Connected" in ui.mic_status.cget("text")
    wait(ui, lambda: "IDLE_LISTENING" in ui.listen_chip.cget("text") and bg(ui.listen_chip) == COLORS[Tone.BLUE][0])
    assert "TRAC" in ui.listen_chip.cget("text") and "Track" in ui.listen_chip.cget("text")


def test_wake_then_command_updates_the_dashboard(ui):
    ui.rig.push(wake_chunk("track"))
    wait(ui, lambda: "WAKE WORD DETECTED" in ui.listen_chip.cget("text"))
    assert bg(ui.listen_chip) == COLORS[Tone.YELLOW][0] and "Track" in ui.wake_var.get()
    assert float(ui.countdown["value"]) > 3.0
    ui.rig.push(say_chunk("chassis tools"))
    wait(ui, lambda: ui.time_var.get().endswith("ms"))
    assert ui.intent_var.get() == "SELECT_CHASSIS_TOOLS" and ui.valid_chip.cget("text") == "VALID"
    assert bg(ui.valid_chip) == COLORS[Tone.GREEN][0]
    assert ui.state_chip.cget("text") == "ACCESS_PENDING" and bg(ui.state_chip) == COLORS[Tone.YELLOW][0]
    assert "Chassis Service" in ui.compartment_var.get()
    assert ui.action_var.get() == "Chassis Service compartment selected."
    assert "COMMAND_ACCEPTED" in ui.listen_chip.cget("text") and bg(ui.listen_chip) == COLORS[Tone.GREEN][0]
    assert len(ui.tree.get_children()) == 1


def test_stop_invalid_and_timeout_are_red(ui):
    say(ui, "trac", "stop")
    assert ui.state_chip.cget("text") == "PAUSED" and bg(ui.state_chip) == COLORS[Tone.RED][0]
    assert bg(ui.listen_chip) == COLORS[Tone.RED][0] and "COMMAND_ACCEPTED" in ui.listen_chip.cget("text")

    ui.time_var.set("")
    say(ui, "track", "open the doors")
    assert ui.valid_chip.cget("text") == "INVALID" and bg(ui.valid_chip) == COLORS[Tone.RED][0]
    assert ui.action_var.get() == "Command not recognized. Please try again."
    assert ui.state_chip.cget("text") == "PAUSED"

    ui.time_var.set("")
    ui.rig.push(wake_chunk("trac"))
    wait(ui, lambda: "WAKE WORD DETECTED" in ui.listen_chip.cget("text"))
    ui.rig.clock.t += 4
    ui.rig.push(*[silence()] * 40)
    wait(ui, lambda: ui.time_var.get().endswith("ms"))
    assert ui.valid_chip.cget("text") == "TIMEOUT" and bg(ui.valid_chip) == COLORS[Tone.RED][0]
    assert "COMMAND_TIMEOUT" in ui.listen_chip.cget("text")
    assert ui.action_var.get() == "No command heard. Returning to wake-word listening."


def test_unavailable_microphone_turns_the_listening_indicator_gray(ui):
    ui.rig.capture._last_callback = time.monotonic() - 10
    wait(ui, lambda: "NOT LISTENING" in ui.listen_chip.cget("text"))
    assert bg(ui.listen_chip) == COLORS[Tone.GRAY][0]


def test_test_mode_trial_with_enter_key_and_metrics(ui):
    ui.mode_var.set("test")
    ui._on_mode_changed()
    assert ui.test_frame.winfo_manager() == "grid"
    ui._start_trial()
    assert "select the expected command" in ui.status_var.get()

    ui.expected_box.set("TRAC, stop")
    ui.root.focus_force()
    wait(ui, lambda: ui.root.focus_get() == ui.root)
    ui.root.event_generate("<Return>")
    wait(ui, lambda: ui.controller.trial_status() is not None)
    wait(ui, lambda: "Armed" in ui.trial_var.get())

    say(ui, "trac", "stop")
    assert "100.0%" in ui.e2e_chip.cget("text") and "(1/1)" in ui.e2e_chip.cget("text")
    assert bg(ui.e2e_chip) == COLORS[Tone.GREEN][0]
    assert "100.0%" in ui.wake_rate_chip.cget("text") and "100.0%" in ui.post_chip.cget("text")

    ui.time_var.set("")
    ui._start_trial()
    say(ui, "trac", "follow")                               # wake ok, wrong intent
    assert "50.0%" in ui.e2e_chip.cget("text") and bg(ui.e2e_chip) == COLORS[Tone.RED][0]
    assert "Trial 2: FAIL" in ui.status_var.get()


def test_cancel_trial_and_new_session_buttons(ui):
    ui.mode_var.set("test")
    ui._on_mode_changed()
    ui.expected_box.set("TRAC, follow")
    ui._start_trial()
    ui._cancel_trial()
    wait(ui, lambda: "voided" in ui.status_var.get())
    ui._new_session()
    assert "Started test session" in ui.status_var.get()


def test_false_wake_run_counts_every_wake_event(ui):
    ui.mode_var.set("false_wake")
    ui._on_mode_changed()
    assert ui.fw_frame.winfo_manager() == "grid"
    ui.condition_box.set("ordinary conversation")
    ui._start_run()
    ui.rig.push(wake_chunk("track"))
    wait(ui, lambda: ui.false_chip.cget("text") == "1")
    assert bg(ui.false_chip) == COLORS[Tone.RED][0]
    wait(ui, lambda: "1 false wake" in ui.run_var.get())
    ui._stop_run()
    assert "Run finished: 1 false wake" in ui.run_var.get()


def test_marking_the_last_wake_as_false(ui):
    ui._flag_false()
    assert "No wake event" in ui.status_var.get()
    say(ui, "trac", "follow")
    ui._flag_false()
    assert ui.false_chip.cget("text") == "1" and "counted as a false wake" in ui.status_var.get()
