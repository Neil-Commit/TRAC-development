"""Microphone enumeration and CONTINUOUS"""

from __future__ import annotations
import math
import queue
import sys
import time
from array import array
from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional, Protocol, Sequence, Union

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2           
STALE_AFTER_SECONDS = 1.5        
MAX_QUEUED_CHUNKS = 600          
HIDDEN_HOST_APIS = {"Windows WDM-KS"}  


class AudioError(RuntimeError):
    """Raised for audio problems that the UI should explain to the user."""

@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    host_api: str
    is_default: bool

    @property
    def label(self) -> str:
        suffix = " (default)" if self.is_default else ""
        return f"{self.name} [{self.host_api}]{suffix}"


def _load_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise AudioError("The 'sounddevice' package is not installed. "
                         "Run: pip install -r requirements.txt") from exc
    except OSError as exc:
        raise AudioError(f"PortAudio could not be loaded ({exc}). On Debian/Ubuntu run: "
                         "sudo apt install libportaudio2") from exc
    return sd


def list_input_devices(sd_module: Any = None) -> List[AudioDevice]:
    """All devices that can record, flagging the system default."""
    sd = sd_module or _load_sounddevice()
    try:
        devices = sd.query_devices()
        host_apis = sd.query_hostapis()
        default_index = sd.default.device[0]
    except Exception as exc:  
        raise AudioError(f"Could not query audio devices: {exc}") from exc
    result = []
    for index, dev in enumerate(devices):
        if dev["max_input_channels"] <= 0:
            continue
        host = host_apis[dev["hostapi"]]["name"]
        if host in HIDDEN_HOST_APIS:
            continue
        result.append(AudioDevice(index, dev["name"], host, index == default_index))
    return result


def pick_device(devices: Sequence[AudioDevice], wanted: Union[None, int, str]) -> Optional[AudioDevice]:
    """Choose a device from the config/CLI value: None -> system default, int or digits -> index,
    other text -> first device whose name contains it (case-insensitive)."""
    if wanted is None:
        return next((d for d in devices if d.is_default), devices[0] if devices else None)
    if isinstance(wanted, int) or str(wanted).isdigit():
        return next((d for d in devices if d.index == int(wanted)), None)
    return next((d for d in devices if str(wanted).lower() in d.name.lower()), None)


def reinitialize_audio_backend(sd_module: Any = None) -> None:
    sd = sd_module or _load_sounddevice()
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass  


def pcm16_rms(chunk: bytes) -> float:
    """RMS of little-endian int16 PCM (0..32768)."""
    usable = len(chunk) // SAMPLE_WIDTH_BYTES * SAMPLE_WIDTH_BYTES
    if usable == 0:
        return 0.0
    samples = array("h")
    samples.frombytes(chunk[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def rms_to_level(rms: float, floor_db: float = -60.0) -> float:
    """Map RMS to a 0..1 meter value on a dBFS scale (floor_db -> 0, full scale -> 1)."""
    if rms <= 0:
        return 0.0
    db = 20.0 * math.log10(min(rms, 32768.0) / 32768.0)
    return max(0.0, min(1.0, (db - floor_db) / -floor_db))


class AudioProcessor(Protocol):

    def process(self, pcm: bytes) -> bytes: ...

class PassthroughProcessor:
    def process(self, pcm: bytes) -> bytes:
        return pcm


class MicStatus(str, Enum):
    NO_DEVICE = "NO_DEVICE"          
    CONNECTED = "CONNECTED"
    DISCONNECTED = "DISCONNECTED"   
    ERROR = "ERROR"                 


class AudioCapture:
    """Keeps one input stream open and queues every processed block on ``chunks``."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, block_ms: int = 100,
                 processor: Optional[AudioProcessor] = None, sd_module: Any = None,
                 *, timed_blocks: int = 0):
        self._timed = timed_blocks
        self._rate = sample_rate
        self._block = int(sample_rate * block_ms / 1000)
        self._processor: AudioProcessor = processor or PassthroughProcessor()
        self._sd = sd_module
        self._stream: Any = None
        self._level = 0.0
        self._last_callback = 0.0
        self._error = ""
        self._device: Optional[AudioDevice] = None
        self.chunks: "queue.Queue[bytes]" = queue.Queue(maxsize=timed_blocks or MAX_QUEUED_CHUNKS)
        self.dropped_chunks = 0
        self.generation = 0    

    def open(self, device: AudioDevice) -> None:
        """Open (or reopen) a microphone. Raises AudioError with an actionable message."""
        self.close()
        self._device = device
        sd = self._sd or _load_sounddevice()
        try:
            stream = sd.RawInputStream(
                samplerate=self._rate, channels=CHANNELS, dtype="int16", device=device.index,
                blocksize=self._block, callback=self._callback,
            )
            stream.start()
        except Exception as exc:
            self._error = (f"Could not open '{device.name}' at {self._rate} Hz mono: {exc}. "
                           "Try another entry for the same microphone (e.g. the MME or DirectSound "
                           "version) or another device.")
            raise AudioError(self._error) from exc
        self._error = ""
        self._stream = stream
        self._last_callback = time.monotonic()

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._level = 0.0
        self.clear_chunks()
        self.generation += 1

    def clear_chunks(self) -> None:
        while True:
            try:
                self.chunks.get_nowait()
            except queue.Empty:
                return

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        data = bytes(indata)
        self._last_callback = time.monotonic()
        self._level = rms_to_level(pcm16_rms(data))
        try:
            block = self._processor.process(data)
            if self._timed:
                if status:
                    self.dropped_chunks += 1
                    return
                delay = getattr(time_info, "currentTime", 0.) - getattr(time_info, "inputBufferAdcTime", 0.)
                if not math.isfinite(delay) or delay < 0:
                    self.dropped_chunks += 1
                    return
                stamp = self._last_callback - (delay or self._block / self._rate)
                self.chunks.put_nowait((stamp, block))
            else:
                self.chunks.put_nowait(block)
        except queue.Full:
            self.dropped_chunks += 1

    @property
    def level(self) -> float:
        return self._level

    @property
    def device(self) -> Optional[AudioDevice]:
        return self._device

    @property
    def device_name(self) -> str:
        return self._device.name if self._device else ""

    @property
    def status(self) -> MicStatus:
        if self._stream is None:
            if self._error:
                return MicStatus.ERROR
            return MicStatus.DISCONNECTED if self._device else MicStatus.NO_DEVICE
        if time.monotonic() - self._last_callback > STALE_AFTER_SECONDS:
            return MicStatus.DISCONNECTED
        return MicStatus.CONNECTED

    @property
    def status_message(self) -> str:
        status = self.status
        if status == MicStatus.CONNECTED:
            return f"Connected: {self._device.name}"
        if status == MicStatus.ERROR:
            return self._error
        if status == MicStatus.DISCONNECTED:
            name = self._device.name if self._device else "microphone"
            return f"Disconnected: no audio from {name}. Reconnect it and press Refresh."
        return "No microphone selected"
