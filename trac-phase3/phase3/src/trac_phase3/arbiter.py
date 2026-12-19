from __future__ import annotations

from .contracts import SupervisorDecision, VoiceIntent, WorkerHealth, State
from .command_state import CommandState
from .safety_policy import tracking_blocks, unhealthy


class DecisionEngine:
    """Fail-closed supervisor. Only this decision can authorize virtual wheel motion."""

    def __init__(self, cfg, limits):
        self.cfg, self.limits = cfg, limits
        self.state = CommandState()
        self.samples, self.generations = {}, {}
        self.counter = 0
        self.was_ready = False

    def reset(self, now: float) -> None:
        self.samples.clear()
        self.state.disarm(now)
        self.was_ready = False

    def decide(self, events, health, faults, connected: bool, now: float) -> SupervisorDecision:
        self.counter += 1
        s = self.state
        generation = {k: h.restarts for k, h in health.items()}
        if self.generations and generation != self.generations:
            self.reset(now)
        self.generations = generation
        voice = []
        for e in events:
            if isinstance(e.payload, VoiceIntent):
                voice.append(e)
            elif isinstance(e.payload, WorkerHealth):
                if e.payload.state != State.HEALTHY:
                    faults = {**faults, e.source: e.payload.error or e.payload.state.value}
            else:
                self.samples[e.source] = e
        blocks = []
        if s.emergency:
            blocks.append(("emergency", "emergency stop"))
        blocks.extend(sorted(faults.items()))
        if not connected:
            blocks.append(("actuator", "actuator disconnected"))
        blocks.extend(unhealthy(health, self.limits, now))
        deadlines = [now + 0.30]
        deadlines.extend(health[k].last_event + limit for k, limit in self.limits.items() if k in health)
        for name in ("tracking", "lidar"):
            if name not in self.limits:
                continue
            sample = self.samples.get(name)
            ttl = self.cfg["tracking_ttl_s"] if name == "tracking" else self.limits[name]
            if sample is None or not 0 <= now - sample.timestamp_monotonic < ttl:
                blocks.append((name, f"{name} missing or stale"))
            else:
                deadlines.append(sample.timestamp_monotonic + ttl)
        # Recovery needs a fresh FOLLOW. A brief tag conflict only holds the wheels at zero.
        ready = not blocks
        if not ready or not self.was_ready:
            s.disarm(now)
        self.was_ready = ready
        t = self.samples.get("tracking")
        if t:
            blocks.extend(tracking_blocks(t.payload, self.cfg["tag_id"], now))
            deadlines.append(t.payload.pose_expires)
        scan = self.samples.get("lidar")
        if "lidar" in self.limits and scan:
            p = scan.payload
            if p.stop_required or p.closest_distance_m <= self.cfg["lidar"]["stop_distance_m"]:
                blocks.append(("lidar", "obstacle stop"))
        s.consume(voice, ready, now, self.limits["voice"])
        if not s.follow:
            blocks.append(("stop", "STOP latched"))
        if s.compartment:
            blocks.append(("compartment", f"{s.compartment} selected"))
        if blocks:
            return SupervisorDecision(self.counter, False, 0., 0., blocks[0][1],
                                      tuple(dict.fromkeys(k for k, _ in blocks)), s.compartment, now + .30)
        p = t.payload
        v, w = p.suggested_forward_mps, p.suggested_turn_rps
        return SupervisorDecision(self.counter, bool(v or w), v, w, p.reason, (), "", min(deadlines))
