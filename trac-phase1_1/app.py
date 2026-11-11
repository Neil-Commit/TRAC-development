"""TRAC Phase 1.1: always-listening wake-word voice-command"""

from __future__ import annotations
import argparse
import sys
import wave
from pathlib import Path
from typing import List, Optional, Sequence

from src.audio_input import AudioCapture, AudioError, list_input_devices, pick_device
from src.command_processor import CommandProcessor
from src.config_loader import DEFAULT_CONFIG_DIR, AppConfig, ConfigError, load_all
from src.controller import VoiceController
from src.event_models import CommandKind, Tone
from src.listening_engine import (CommandFinished, EngineConfig, ListeningEngine, WakeDetected)
from src.recognizer import RecognizerError, VoskBackend


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TRAC Phase 1.1 wake-word voice-command simulator")
    p.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p.add_argument("--logs-dir", type=Path, help="CSV output folder (overrides settings.yaml)")
    p.add_argument("--model", type=Path, help="Vosk model folder (overrides settings.yaml)")
    p.add_argument("--device", help="microphone: device index or part of its name (overrides settings.yaml)")
    p.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    p.add_argument("--check-model", action="store_true", help="load the model, show both grammars, exit")
    p.add_argument("--text", action="append", metavar="PHRASE", help='simulate a typed phrase, e.g. "TRAC, stop" (repeatable)')
    p.add_argument("--wav", type=Path, help="replay this 16 kHz mono 16-bit WAV through wake + command recognition")
    return p.parse_args(argv)


def cmd_list_devices() -> int:
    try:
        devices = list_input_devices()
    except AudioError as exc:
        print(f"Audio error: {exc}", file=sys.stderr)
        return 1
    if not devices:
        print("No input devices found. Plug in or enable a microphone, then run again.")
        return 1
    for d in devices:
        print(f"{d.index:>3}  {d.label}")
    return 0


def print_result(processed) -> None:
    print(processed.event.to_json())
    print(f"  outcome    : {processed.kind.value}")
    print(f"  transcript : {processed.transcript!r}")
    print(f"  state      : {processed.snapshot.state.value}")
    print(f"  response   : {processed.response_text}")


def cmd_text(phrases: Sequence[str], cfg: AppConfig) -> int:
    processor = CommandProcessor(cfg.commands, cfg.tool_status)
    for phrase in phrases:
        print(f'> "{phrase}"')
        print_result(processor.process_text(phrase, cfg.settings.wake.phrases))
    return 0


def cmd_check_model(cfg: AppConfig) -> int:
    model = cfg.settings.model_path
    print(f"Model folder: {model}")
    try:
        backend = VoskBackend(model, cfg.settings, cfg.commands)
    except RecognizerError as exc:
        print(f"PROBLEM: {exc}", file=sys.stderr)
        return 1
    print(f"Model loaded.\n  wake grammar   : {', '.join(backend.wake_plan.phrases)}")
    print(f"  command grammar: {', '.join(backend.command_plan.phrases)}")
    for warning in backend.warnings:
        print(f"  WARNING: {warning}")
    return 0


def build_engine(cfg: AppConfig, processor: CommandProcessor) -> ListeningEngine:
    backend = VoskBackend(cfg.settings.model_path, cfg.settings, cfg.commands)
    engine = ListeningEngine(EngineConfig.from_settings(cfg.settings), backend.wake, backend.command, processor.mapper.map)
    engine.warnings = backend.warnings   
    return engine


def replay(pcm: bytes, engine: ListeningEngine, processor: CommandProcessor, block_ms: int = 100,
           tail_s: Optional[float] = None, sample_rate: int = 16000) -> List[str]:
    """Run raw 16 kHz mono PCM"""
    block = sample_rate * 2 * block_ms // 1000
    lines: List[str] = []
    tail = bytes(int(sample_rate * 2 * (tail_s if tail_s is not None else 6.0)))
    data = pcm + tail
    for i in range(0, len(data), block):
        for event in engine.process_audio(data[i:i + block]):
            if isinstance(event, WakeDetected):
                lines.append(f'[{event.audio_time:6.2f}s] WAKE DETECTED: "{event.word}"')
            elif isinstance(event, CommandFinished):
                processed = processor.finish(event.wake_word, event.kind, event.raw_transcript, event.intent)
                lines.append(f"[{event.audio_time:6.2f}s] {event.kind.value}: raw={event.raw_transcript!r} "
                             f"-> state {processed.snapshot.state.value}")
                lines.append("          " + processed.event.to_json())
                lines.append(f"          {processed.response_text}")
    if not lines:
        lines.append("No wake word detected in this audio.")
    return lines


def cmd_wav(path: Path, cfg: AppConfig) -> int:
    try:
        with wave.open(str(path), "rb") as wf:
            if (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (16000, 1, 2):
                print("WAV must be 16 kHz, mono, 16-bit PCM.", file=sys.stderr)
                return 2
            pcm = wf.readframes(wf.getnframes())
    except (OSError, wave.Error) as exc:
        print(f"Could not read {path}: {exc}", file=sys.stderr)
        return 2
    processor = CommandProcessor(cfg.commands, cfg.tool_status)
    try:
        engine = build_engine(cfg, processor)
    except RecognizerError as exc:
        print(f"Recognizer error: {exc}", file=sys.stderr)
        return 1
    print("\n".join(replay(pcm, engine, processor, cfg.settings.audio.block_ms)))
    return 0


def run_dashboard(cfg: AppConfig) -> int:
    try:
        import tkinter as tk
        from src.ui import Dashboard
    except ImportError as exc:
        print(f"Tkinter is not available ({exc}). On Debian/Ubuntu: sudo apt install python3-tk", file=sys.stderr)
        return 1
    processor = CommandProcessor(cfg.commands, cfg.tool_status)
    capture = AudioCapture(cfg.settings.audio.sample_rate, cfg.settings.audio.block_ms)
    controller = VoiceController(cfg, processor, capture, lambda: build_engine(cfg, processor))
    root = tk.Tk()
    Dashboard(root, controller, cfg)
    controller.start()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        controller.shutdown()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.list_devices:
        return cmd_list_devices()
    try:
        cfg = load_all(args.config_dir)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    device = None
    if args.device is not None:
        device = int(args.device) if args.device.isdigit() else args.device
    cfg = cfg.with_overrides(model_path=args.model, logs_dir=args.logs_dir, device=device)
    if args.text:
        return cmd_text(args.text, cfg)
    if args.check_model:
        return cmd_check_model(cfg)
    if args.wav:
        return cmd_wav(args.wav, cfg)
    return run_dashboard(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
