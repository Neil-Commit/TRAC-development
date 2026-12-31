"""Collect JSONL in a separate consumer. The supervisor never waits on file I/O."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trac_phase3.registry import PI_PRESETS, load_config
from trac_phase3.runtime import SupervisorRuntime


def values(path):
    return {k.rstrip(":"): int(v) for k, v, *_ in
            (line.split() for line in Path(path).read_text().splitlines() if ":" in line)
            if v.isdigit()}


def machine(runtime):
    mem = values("/proc/meminfo")
    row = dict(t=monotonic(), available_kb=mem["MemAvailable"],
               swap_used_kb=mem["SwapTotal"]-mem["SwapFree"])
    for role, pid in [("supervisor", os.getpid())] + [
            (k, w.process.pid) for k, w in runtime.workers.items() if getattr(w, "process", None)]:
        try:
            stats = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            row[role+"_cpu_s"] = (int(stats[11])+int(stats[12])) / os.sysconf("SC_CLK_TCK")
            memory = values(f"/proc/{pid}/smaps_rollup")
            row[role+"_pss_kb"] = memory["Pss"]
            row[role+"_rss_kb"] = memory["Rss"]
        except (OSError, KeyError):
            row[role+"_missing"] = True
    temp = Path("/sys/class/thermal/thermal_zone0/temp")
    if temp.exists():
        row["temp_c"] = int(temp.read_text()) / 1000
    if shutil.which("vcgencmd"):
        try:
            row["power"] = subprocess.check_output(["vcgencmd", "get_throttled"], timeout=.5,
                                                   text=True).strip()
        except (OSError, subprocess.SubprocessError):
            row["power"] = "unavailable"
    return row


def summarize(path):
    from collections import Counter
    from math import ceil
    from array import array
    samples = {}
    last_pose = 0
    last_id = lost = verified = 0
    first = last = None
    methods = Counter()
    deferred = visible = frames = missed = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if "decision" in row:
                lost += max(0, row["decision"] - last_id - 1)
                last_id = row["decision"]
            verified += int(row.get("verified", False))
            if "pose_count" in row:
                first = row["t"] if first is None else first
                last = row["t"]
                frames += 1
                missed += row.get("missed", 0)
                visible += int(row.get("tag_visible", False))
                deferred += int(row.get("retry_deferred", False))
                methods[row.get("tag_method", "unknown")] += 1
                if row["pose_count"] == last_pose:
                    row.pop("inference_ms", None)
                last_pose = row["pose_count"]
            for key, value in row.items():
                if key.endswith(("_ms", "_kb", "_c")) and value is not None:
                    samples.setdefault(key, array("d")).append(value)
    print("Verified observations", verified, "missing benchmark ticks", lost)
    if first is not None and last > first:
        print("Tracking FPS", round((frames-1)/(last-first), 2), "tag visible", visible, "of", frames)
        print("Decodes", dict(methods), "deferred retries", deferred, "source gaps", missed)
    for key, data in samples.items():
        ordered = sorted(data)
        print(key, "n", len(data), "p50/p95/p99/max",
              [round(ordered[ceil(len(data)*q)-1], 2) for q in (.50, .95, .99, 1.)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--pi-preset", choices=PI_PRESETS)
    parser.add_argument("--profile", choices=("pi-sensors", "pi-uart"), default="pi-sensors")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        return summarize(args.file)
    if not sys.platform.startswith("linux") or args.seconds < 1:
        parser.error("Collection requires Linux and a positive duration")
    cfg = load_config(profile=args.profile, pi_preset=args.pi_preset)
    runtime = SupervisorRuntime(dict(cfg, benchmark=True))
    with args.file.open("x", encoding="utf-8") as stream:
        runtime.start()
        try:
            deadline, next_sample = monotonic()+args.seconds, 0.
            while monotonic() < deadline:
                if not runtime.thread.is_alive():
                    raise RuntimeError(runtime.read()[1][-5:])
                if monotonic() >= next_sample:
                    row = machine(runtime)
                    snap, logs = runtime.read()
                    row["health"] = {k: [h.state.value, h.error] for k,h in snap[1].items()} if snap else {}
                    print(json.dumps(row), file=stream, flush=True)
                    next_sample = monotonic()+1.
                while runtime.metrics:
                    print(json.dumps(runtime.metrics.popleft()), file=stream)
                sleep(.05)
        finally:
            runtime.close()
    summarize(args.file)


if __name__ == "__main__":
    main()
