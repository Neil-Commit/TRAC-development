"""Shared test rig: fake microphone + scripted recognizers + fake wall clock around a real VoiceController."""

import csv
import dataclasses
import queue
import time

from src.audio_input import AudioCapture, list_input_devices
from src.command_processor import CommandProcessor
from src.controller import CommandOutcome, ModelStatus, VoiceController, WakeEvent
from src.listening_engine import EngineConfig, ListeningEngine
from fakes import FakeCommand, FakeSD, FakeWake, say_chunk, silence, wake_chunk


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def wait_until(condition, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError("timed out waiting for condition")


def next_update(controller, kinds, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        try:
            update = controller.updates.get(timeout=0.05)
        except queue.Empty:
            continue
        if isinstance(update, kinds):
            return update
    raise AssertionError(f"no {kinds} update arrived")


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


class Rig:
    def __init__(self, config, tmp_path, wake_overrides=None, **logging_overrides):
        s = config.settings
        logging = dataclasses.replace(s.logging, directory=tmp_path, **logging_overrides)
        wake = dataclasses.replace(s.wake, **(wake_overrides or {}))
        self.cfg = dataclasses.replace(config, settings=dataclasses.replace(s, logging=logging, wake=wake))
        self.sd, self.clock = FakeSD(), Clock()
        self.capture = AudioCapture(sd_module=self.sd)
        self.capture.open(list_input_devices(self.sd)[0])
        self.wake, self.cmd = FakeWake(), FakeCommand()
        self.processor = CommandProcessor(self.cfg.commands, self.cfg.tool_status)
        self.engine_config = EngineConfig.from_settings(self.cfg.settings)
        self.controller = VoiceController(
            self.cfg, self.processor, self.capture,
            lambda: ListeningEngine(self.engine_config, self.wake, self.cmd, self.processor.mapper.map),
            monotonic=self.clock)
        self.pushed = 0
        self.tmp = tmp_path

    def start(self):
        self.controller.start()
        assert next_update(self.controller, ModelStatus).ready
        return self

    def push(self, *blocks):
        # Feed simulated time without overrunning the bounded real-time queue.
        # Tests for actual overflow drive the stream directly.
        dropped = self.capture.dropped_chunks
        for b in blocks:
            if self.capture.chunks.full():
                wait_until(lambda: not self.capture.chunks.full())
            self.sd.last_stream.push(b)
            self.pushed += len(b) // 2
        assert self.capture.dropped_chunks == dropped
        wait_until(lambda: self.controller._engine.audio_time * 16000 >= self.pushed - 1)

    def idle(self, seconds):
        self.push(*[silence()] * int(seconds * 10))

    def speak(self, wake="trac", text="stop", delay=1.0):
        """Wake word, `delay` wall-seconds pass, then the command. Returns (WakeEvent, CommandOutcome)."""
        self.push(wake_chunk(wake))
        ev = next_update(self.controller, WakeEvent)
        self.clock.t += delay
        self.push(say_chunk(text))
        return ev, next_update(self.controller, CommandOutcome)
