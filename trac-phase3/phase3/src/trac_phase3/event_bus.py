from collections import deque
from threading import Lock
from .contracts import (VERSION, Intent, WorkerEvent, WorkerHealth, State, TrackingObservation,
                        VoiceIntent, ObstacleObservation, bounded, number)


def valid_payload(p):
    if isinstance(p, WorkerHealth):
        return (isinstance(p.state, State) and number(p.last_event) and p.last_event >= 0
                and all(type(n) is int and n >= 0 for n in (p.restarts, p.sequence))
                and isinstance(p.error, str) and len(p.error) <= 1024)
    if isinstance(p, VoiceIntent):
        return (isinstance(p.intent, Intent) and p.compartment in (None, "ENGINE", "CHASSIS", "ELECTRICAL")
                and all(isinstance(x, str) and len(x) <= 2048 for x in (p.report, p.transcript_summary)))
    if isinstance(p, ObstacleObservation):
        return type(p.stop_required) is bool and number(p.closest_distance_m) and p.closest_distance_m >= 0
    if not isinstance(p, TrackingObservation):
        return False
    progress = p.conflict_progress
    return (all(type(x) is bool for x in (p.tag_visible, p.person_verified, p.identity_conflict,
                                          p.person_changed, p.ambiguous, p.valid))
            and (p.tag_id is None or type(p.tag_id) is int and 0 <= p.tag_id < 587)
            and (progress is None or isinstance(progress, tuple) and len(progress) == 2
                 and all(type(n) is int for n in progress) and 0 <= progress[0] <= progress[1] > 0)
            and all(x is None or number(x) for x in (p.distance_m, p.angle_deg))
            and all(isinstance(x, str) and len(x) <= 1024 for x in (p.reason, p.status))
            and number(p.pose_expires) and bounded(p.suggested_forward_mps, p.suggested_turn_rps))


class EventBus:
    """One producer per source. Faults survive queue drain until explicit restart."""
    def __init__(self, types, capacity=32):
        self.types = types
        self.capacity = capacity
        self.lock = Lock()
        self.latest, self.last, self.faults = {}, {}, {}
        self.fifo = deque()
        self.dropped = 0

    def publish(self, e, now):
        with self.lock:
            if not isinstance(e, WorkerEvent) or not isinstance(e.source, str) or e.source not in self.types:
                self.faults["supervisor"] = "unknown event source"
                return False
            src = e.source
            seq, stamp = self.last.get(src, (0, 0.))
            p = e.payload
            if (type(e.contract_version) is not int or e.contract_version != VERSION
                    or type(e.sequence) is not int or e.sequence <= seq
                    or not number(e.timestamp_monotonic) or not stamp <= e.timestamp_monotonic <= now
                    or not isinstance(p, (self.types[src], WorkerHealth)) or not valid_payload(p)
                    or isinstance(p, WorkerHealth) and p.last_event > now):
                self.faults[src] = "invalid or out-of-order event"
                return False
            self.last[src] = e.sequence, e.timestamp_monotonic
            if isinstance(p, WorkerHealth) and p.state in (State.FAULT, State.STOPPED, State.STALE):
                self.faults[src] = p.error or p.state.value
            if isinstance(p, (TrackingObservation, ObstacleObservation)):
                self.dropped += int(src in self.latest)
                self.latest[src] = e
            elif len(self.fifo) < self.capacity:
                self.fifo.append(e)
            else:
                self.faults[src] = "control queue overflow"
                return False
            return True

    def drain(self):
        with self.lock:
            items = list(self.fifo) + list(self.latest.values())
            self.fifo.clear()
            self.latest.clear()
            return items, self.faults.copy()

    def reset(self, source):
        with self.lock:
            self.faults.pop(source, None)
            self.latest.pop(source, None)
            self.last.pop(source, None)
            self.fifo = deque(e for e in self.fifo if e.source != source)
