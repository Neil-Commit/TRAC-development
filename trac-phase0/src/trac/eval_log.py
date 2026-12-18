from __future__ import annotations

import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

COLUMNS = ["time_s", "frame_id", "mode", "nav_state", "linear_mps", "angular_rps", "assigned_tag_visible",
           "target_status", "since_verified_s", "num_people", "identity_conflict", "pose_inference_ms",
           "camera_fps", "processing_fps", "operator_flag"]


class EvalLogger:
    """Writes one CSV row per processed frame. Never raises into the frame loop."""

    def __init__(self, path: Path, mode: str, clock: Callable[[], float] = time.monotonic):
        self.path = Path(path)
        self._mode = mode
        self._clock = clock
        self._t0: Optional[float] = None
        self._flag = ""
        self.error: Optional[str] = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._fh)
            self._writer.writerow(COLUMNS)
        except OSError as exc:
            self._fh = None
            self.error = f"cannot write {self.path}: {exc}"

    def flag(self, text: str) -> None:
        """Attach an operator note (e.g. WRONG_PERSON) to the next row."""
        self._flag = text

    def log(self, result, perf=None) -> None:
        if self._fh is None:
            return
        try:
            now = self._clock()
            self._t0 = now if self._t0 is None else self._t0
            d, t = result.decision, getattr(result, "target", None)
            self._writer.writerow([
                f"{now - self._t0:.3f}", getattr(result, "frame_id", ""), self._mode, d.state.value,
                f"{d.command.linear_mps:.4f}", f"{d.command.angular_rps:.4f}",
                int(result.nav_input.assigned_tag_visible),
                "" if t is None else t.status.value,
                "" if t is None or t.since_verified_s is None else f"{t.since_verified_s:.2f}",
                "" if t is None else t.num_people,
                "" if t is None else int(t.identity_conflict),
                "" if perf is None or not perf.pose_inference_ms else f"{perf.pose_inference_ms:.1f}",
                "" if perf is None else f"{perf.camera_fps:.1f}",
                "" if perf is None else f"{perf.processing_fps:.1f}", self._flag,
            ])
            self._flag = ""
            self._fh.flush()
        except (OSError, ValueError) as exc:
            self.error = str(exc)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ------------------------------------------------------------------------------ summary
def _f(value: str) -> Optional[float]:
    try:
        return float(value) if value != "" else None
    except ValueError:
        return None


def summarize(path: Path, min_episode_frames: int = 3) -> Dict[str, object]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: Dict[str, object] = {"file": Path(path).name, "frames": len(rows)}
    if not rows:
        return out
    t = [_f(r["time_s"]) or 0.0 for r in rows]
    is_stop = [r["nav_state"].endswith("_STOP") for r in rows]
    visible = [r["assigned_tag_visible"] == "1" for r in rows]
    status = [r["target_status"] for r in rows]
    nonzero = [(_f(r["linear_mps"]) or 0.0) != 0.0 or (_f(r["angular_rps"]) or 0.0) != 0.0 for r in rows]
    out["mode"] = rows[0]["mode"]
    out["duration_s"] = round(t[-1] - t[0], 2)
    out["nonzero_commands_tag_absent"] = sum(1 for nz, v in zip(nonzero, visible) if nz and not v)
    out["nonzero_commands_target_unverified"] = sum(
        1 for nz, s in zip(nonzero, status) if nz and s not in ("", "TAG_VERIFIED"))
    out["wrong_person_flags"] = sum(1 for r in rows if r["operator_flag"] == "WRONG_PERSON")
    out["verified_frames"] = sum(1 for s in status if s == "TAG_VERIFIED")
    out["wrong_person_flag_rate"] = (round(out["wrong_person_flags"] / out["verified_frames"], 4)
                                     if out["verified_frames"] else None)
    out["association_rate_est"] = (None if out["wrong_person_flag_rate"] is None
                                   else round(1.0 - out["wrong_person_flag_rate"], 4))

    # tag-absence episodes and reacquisition time
    episodes, i, n = [], 0, len(rows)
    while i < n:
        if visible[i]:
            i += 1
            continue
        j = i
        while j < n and not visible[j]:
            j += 1
        if j - i >= min_episode_frames:
            reacq = next((t[k] - t[i] for k in range(j, n) if visible[k] and not is_stop[k]), None)
            frames_pred = sum(1 for k in range(i, j) if status[k] == "PERSON_PREDICTED")
            episodes.append({"start_s": t[i], "duration_s": t[j - 1] - t[i], "reacq_s": reacq,
                             "predicted_fraction": frames_pred / (j - i)})
        i = j
    out["tag_absence_episodes"] = len(episodes)
    reacqs = [e["reacq_s"] for e in episodes if e["reacq_s"] is not None]
    out["reacquisition_s_mean"] = round(statistics.mean(reacqs), 2) if reacqs else None
    out["reacquisition_s_max"] = round(max(reacqs), 2) if reacqs else None
    out["unreacquired_episodes"] = sum(1 for e in episodes if e["reacq_s"] is None)

    if any(status):   # Phase 0.1 only
        losses, ever = [], False
        for k in range(n):
            ever = ever or status[k] == "TAG_VERIFIED"
            if ever and status[k] == "TARGET_LOST" and k > 0 and status[k - 1] not in ("TARGET_LOST", "UNCALIBRATED", ""):
                end = next((m for m in range(k, n) if status[m] == "TAG_VERIFIED"), None)
                losses.append((t[end] - t[k]) if end is not None else None)
        out["target_loss_events"] = len(losses)
        known = [d for d in losses if d is not None]
        out["target_loss_duration_s_total"] = round(sum(known), 2)
        out["target_lost_at_end"] = sum(1 for d in losses if d is None)
        conflict = [r["identity_conflict"] == "1" for r in rows]
        out["identity_conflict_events"] = sum(1 for k in range(n) if conflict[k] and (k == 0 or not conflict[k - 1]))
        out["identity_conflict_frames"] = sum(conflict)
        out["nonzero_commands_during_conflict"] = sum(1 for nz, c in zip(nonzero, conflict) if nz and c)
        out["predicted_fraction_of_absence"] = (
            round(statistics.mean(e["predicted_fraction"] for e in episodes), 3) if episodes else None)
    for key, name in (("processing_fps", "processing_fps_mean"), ("camera_fps", "camera_fps_mean")):
        vals = [v for v in (_f(r[key]) for r in rows) if v]
        out[name] = round(statistics.mean(vals), 1) if vals else None
    inf = sorted(v for v in (_f(r["pose_inference_ms"]) for r in rows) if v)
    out["pose_inference_ms_mean"] = round(statistics.mean(inf), 1) if inf else None
    out["pose_inference_ms_p95"] = round(inf[min(len(inf) - 1, int(0.95 * len(inf)))], 1) if inf else None
    return out


def format_summaries(summaries: Sequence[Dict[str, object]]) -> str:
    keys: List[str] = []
    for s in summaries:
        keys += [k for k in s if k not in keys]
    width = max(len(k) for k in keys) + 2
    lines = [" " * width + "  ".join(f"{str(s.get('file', '?')):>22}" for s in summaries)]
    for k in keys:
        if k == "file":
            continue
        lines.append(f"{k:<{width}}" + "  ".join(f"{'-' if s.get(k) is None else str(s.get(k)):>22}" for s in summaries))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m trac.eval_log LOG.csv [LOG2.csv ...]", file=sys.stderr)
        return 2
    try:
        print(format_summaries([summarize(Path(a)) for a in args]))
    except OSError as exc:
        print(f"Cannot read log: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
