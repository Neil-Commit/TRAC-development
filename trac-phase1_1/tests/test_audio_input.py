import struct
import time

import pytest

from src.audio_input import (MAX_QUEUED_CHUNKS, AudioCapture, AudioError, AudioDevice, MicStatus, PassthroughProcessor,
                             SAMPLE_RATE, list_input_devices, pcm16_rms, pick_device, rms_to_level)
from fakes import CHUNK_100MS, FakeSD


def test_level_meter_scale():
    assert rms_to_level(0) == 0.0 and rms_to_level(32768) == 1.0 and rms_to_level(1) == 0.0
    assert 0.0 < rms_to_level(1000) < rms_to_level(10000) < 1.0


def test_rms_of_known_signals():
    assert pcm16_rms(b"") == 0.0 and pcm16_rms(b"\x01") == 0.0
    assert pcm16_rms(struct.pack("<4h", 1000, -1000, 1000, -1000)) == pytest.approx(1000.0)


def test_only_input_devices_are_listed_and_default_is_marked():
    devices = list_input_devices(FakeSD())
    assert [d.name for d in devices] == ["Built-in Mic", "USB Mic"]
    assert devices[0].is_default and not devices[1].is_default
    assert devices[1].label == "USB Mic [Windows WASAPI]"


def test_query_failure_becomes_audio_error():
    class Broken(FakeSD):
        def query_devices(self):
            raise OSError("PortAudio exploded")
    with pytest.raises(AudioError):
        list_input_devices(Broken())


DEVICES = [AudioDevice(3, "Built-in Mic", "MME", True), AudioDevice(7, "USB Headset", "MME", False)]


@pytest.mark.parametrize("wanted,index", [(None, 3), (7, 7), ("7", 7), ("usb", 7), ("BUILT-IN", 3)])
def test_pick_device_from_config_values(wanted, index):
    assert pick_device(DEVICES, wanted).index == index


def test_pick_device_unknown_or_empty():
    assert pick_device(DEVICES, "nothing") is None and pick_device(DEVICES, 99) is None
    assert pick_device([], None) is None
    assert pick_device([DEVICES[1]], None).index == 7        # no default flagged: first device


def make_capture(sd=None, **kw):
    sd = sd or FakeSD()
    return AudioCapture(sd_module=sd, **kw), sd, list_input_devices(sd)[0]


def test_stream_is_opened_as_16khz_mono_int16_with_the_configured_block_size():
    cap, sd, dev = make_capture(block_ms=50)
    cap.open(dev)
    kw = sd.last_stream.kwargs
    assert (kw["samplerate"], kw["channels"], kw["dtype"], kw["device"]) == (SAMPLE_RATE, 1, "int16", dev.index)
    assert kw["blocksize"] == 800
    assert cap.status == MicStatus.CONNECTED and "Built-in Mic" in cap.status_message


def test_open_failure_is_reported_with_advice():
    cap, sd, dev = make_capture(FakeSD(fail_open="Invalid sample rate"))
    with pytest.raises(AudioError, match="Invalid sample rate"):
        cap.open(dev)
    assert cap.status == MicStatus.ERROR and "another" in cap.status_message


def test_initial_status_is_no_device():
    assert AudioCapture(sd_module=FakeSD()).status == MicStatus.NO_DEVICE


def test_every_block_is_queued_continuously_in_order():
    cap, sd, dev = make_capture()
    cap.open(dev)
    blocks = [bytes([i]) * 3200 for i in range(5)]
    for b in blocks:
        sd.last_stream.push(b)
    assert [cap.chunks.get_nowait() for _ in range(5)] == blocks


def test_level_follows_the_incoming_audio():
    cap, sd, dev = make_capture()
    cap.open(dev)
    sd.last_stream.push(b"\x00\x00" * 1600)
    assert cap.level == 0.0
    sd.last_stream.push(struct.pack("<1600h", *([8000] * 1600)))
    assert cap.level > 0.5


def test_a_stalled_consumer_drops_audio_instead_of_blocking_the_callback():
    cap, sd, dev = make_capture()
    cap.open(dev)
    for _ in range(MAX_QUEUED_CHUNKS + 3):
        sd.last_stream.push(CHUNK_100MS)
    assert cap.chunks.qsize() == MAX_QUEUED_CHUNKS and cap.dropped_chunks == 3


def test_reopening_clears_old_audio_and_bumps_the_generation():
    cap, sd, dev = make_capture()
    cap.open(dev)
    sd.last_stream.push(CHUNK_100MS)
    before = cap.generation
    cap.open(list_input_devices(sd)[1])
    assert cap.chunks.empty() and cap.generation > before


def test_silent_device_is_reported_as_disconnected():
    cap, sd, dev = make_capture()
    cap.open(dev)
    cap._last_callback = time.monotonic() - 10
    assert cap.status == MicStatus.DISCONNECTED and "Disconnected" in cap.status_message


def test_close_releases_the_stream():
    cap, sd, dev = make_capture()
    cap.open(dev)
    cap.close()
    assert sd.last_stream.closed and cap.status == MicStatus.DISCONNECTED


def test_noise_suppression_extension_point_is_applied_to_queued_audio():
    class Halve:
        def process(self, pcm):
            return pcm[: len(pcm) // 2]
    sd = FakeSD()
    cap = AudioCapture(processor=Halve(), sd_module=sd)
    cap.open(list_input_devices(sd)[0])
    sd.last_stream.push(CHUNK_100MS)
    assert len(cap.chunks.get_nowait()) == len(CHUNK_100MS) // 2
    assert PassthroughProcessor().process(b"abc") == b"abc"


def test_nothing_is_written_to_disk_by_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cap, sd, dev = make_capture()
    cap.open(dev)
    for _ in range(5):
        sd.last_stream.push(CHUNK_100MS)
    cap.close()
    assert list(tmp_path.iterdir()) == []
