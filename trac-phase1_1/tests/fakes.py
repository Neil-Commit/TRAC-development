"""Test doubles for sounddevice and the two recognition stages (no hardware, no model needed)."""

from types import SimpleNamespace
from typing import List, Optional


class FakeStream:
    def __init__(self, owner, **kwargs):
        self.owner, self.kwargs = owner, kwargs
        self.callback = kwargs["callback"]
        self.started = self.closed = False

    def start(self):
        if self.owner.fail_open:
            raise RuntimeError(self.owner.fail_open)
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True

    def push(self, pcm: bytes):
        self.callback(pcm, len(pcm) // 2, None, None)


class FakeSD:
    """Minimal stand-in for the sounddevice module."""

    def __init__(self, devices=None, hostapis=None, default_input=0, fail_open: Optional[str] = None):
        self._devices = devices if devices is not None else [
            {"name": "Built-in Mic", "hostapi": 0, "max_input_channels": 2},
            {"name": "Speakers", "hostapi": 0, "max_input_channels": 0},
            {"name": "USB Mic", "hostapi": 1, "max_input_channels": 1},
            {"name": "Raw KS Mic", "hostapi": 2, "max_input_channels": 1},
        ]
        self._hostapis = hostapis or [{"name": "MME"}, {"name": "Windows WASAPI"}, {"name": "Windows WDM-KS"}]
        self.default = SimpleNamespace(device=(default_input, 1))
        self.fail_open = fail_open
        self.streams: List[FakeStream] = []

    def query_devices(self):
        return self._devices

    def query_hostapis(self):
        return self._hostapis

    def RawInputStream(self, **kwargs):
        stream = FakeStream(self, **kwargs)
        self.streams.append(stream)
        return stream

    @property
    def last_stream(self) -> FakeStream:
        return self.streams[-1]


BLOCK_BYTES = 3200                     # 100 ms of 16 kHz mono int16


def chunk(tag: bytes = b"", ms: int = 100) -> bytes:
    """A block of fake audio: silence, optionally starting with a marker the fake recognizers react to."""
    size = BLOCK_BYTES * ms // 100
    return (tag + b"\x00" * size)[:size]


def silence(ms: int = 100) -> bytes:
    return chunk(b"", ms)


def wake_chunk(word: str = "trac") -> bytes:
    return chunk(b"WAKE:" + word.encode() + b"\x00")


def say_chunk(text: str) -> bytes:
    """A block that makes FakeCommand report an end-of-utterance result with this text."""
    return chunk(b"SAY:" + text.encode() + b"\x00")


class FakeWake:
    """Reports a wake word when it receives a block made by wake_chunk()."""

    def __init__(self):
        self.fed = 0
        self.resets = 0

    def feed(self, pcm: bytes) -> Optional[str]:
        self.fed += 1
        if pcm.startswith(b"WAKE:"):
            return pcm[5:].split(b"\x00")[0].decode()
        return None

    def reset(self) -> None:
        self.resets += 1


class FakeCommand:
    """Reports a result when it receives a block made by say_chunk(); flush() returns flush_text."""

    def __init__(self):
        self.started = 0
        self.fed: List[bytes] = []
        self.flush_text = ""
        self.flushed = 0

    def start(self) -> None:
        self.started += 1
        self.fed = []

    def feed(self, pcm: bytes) -> Optional[str]:
        self.fed.append(pcm)
        if pcm.startswith(b"SAY:"):
            return pcm[4:].split(b"\x00")[0].decode()
        return None

    def flush(self) -> str:
        self.flushed += 1
        return self.flush_text


CHUNK_100MS = b"\x10\x00" * 1600       # 100 ms of 16 kHz mono int16 (low-level tone), for capture tests
