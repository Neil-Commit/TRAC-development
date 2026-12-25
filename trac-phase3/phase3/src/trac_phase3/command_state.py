from dataclasses import dataclass
from .contracts import Intent, OPEN_REQUESTS


@dataclass
class CommandState:
    follow: bool = False
    emergency: bool = False
    rearm_after: float = -1.
    last_intent: str = ""
    response: str = ""
    follow_pending_until: float = 0.

    def disarm(self, now, reason=""):
        if reason:
            if self.follow:
                self.response = f"Following stopped: {reason}. New FOLLOW required."
            elif self.follow_pending_until:
                self.response = f"FOLLOW cancelled: {reason}. New FOLLOW required."
        self.follow = False
        self.follow_pending_until = 0.
        self.rearm_after = max(self.rearm_after, now)

    def consume(self, events, ready, now, ttl, drawers, decision_id, conflict, wait_for_tracking=False):
        # STOP dominates all FOLLOW requests in the same supervisor cycle.
        stopping = any(e.payload.intent in (Intent.STOP, Intent.CANCEL) for e in events)
        if stopping:
            drawers.hold()
            self.disarm(now)
            stop = any(e.payload.intent == Intent.STOP for e in events)
            self.last_intent = (Intent.STOP if stop else Intent.CANCEL).value
            if not stop:
                drawers.selected = ""
            self.response = "Stopped" if stop else "Cancelled and stopped"
            return
        for e in events:
            p = e.payload
            self.last_intent = p.intent.value
            if now - e.timestamp_monotonic > ttl:
                self.response = "Expired command ignored"
            elif p.intent == Intent.QUERY_STATUS:
                self.response = p.report or "Simulated status unavailable"
            elif (p.intent == Intent.FOLLOW and wait_for_tracking and not self.emergency
                  and e.timestamp_monotonic > self.rearm_after):
                self.follow_pending_until = now + 3.
                self.response = "FOLLOW waiting for valid tracking"
            elif not ready or self.emergency or e.timestamp_monotonic <= self.rearm_after:
                self.response = "Command blocked until ready"
            elif p.intent == Intent.FOLLOW:
                self.follow_pending_until = 0.
                self.follow = not drawers.compartment
                self.response = "Following enabled" if self.follow else "Close drawer first"
            elif p.intent in OPEN_REQUESTS or p.intent == Intent.CLOSE:
                self.disarm(now)
                self.response = drawers.request(p.intent, now, decision_id, conflict)
