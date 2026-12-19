from dataclasses import dataclass
from .contracts import Intent


@dataclass
class CommandState:
    follow: bool = False
    compartment: str = ""
    emergency: bool = False
    rearm_after: float = -1.
    last_intent: str = ""
    response: str = ""

    def disarm(self, now):
        self.follow = False
        self.rearm_after = max(self.rearm_after, now)

    def consume(self, events, ready, now, ttl):
        # STOP dominates all FOLLOW requests in the same supervisor cycle.
        stopping = any(e.payload.intent in (Intent.STOP, Intent.CANCEL) for e in events)
        for e in events:
            p = e.payload
            self.last_intent = p.intent.value
            if p.intent in (Intent.STOP, Intent.CANCEL):
                self.disarm(now)
                if p.intent == Intent.CANCEL:
                    self.compartment = ""
                self.response = "Stopped" if p.intent == Intent.STOP else "Cancelled and stopped"
            elif now - e.timestamp_monotonic > ttl:
                self.response = "Expired command ignored"
            elif p.intent == Intent.QUERY_STATUS:
                self.response = p.report or "Simulated status unavailable"
            elif stopping or not ready or self.emergency or e.timestamp_monotonic <= self.rearm_after:
                self.response = "Command blocked until ready"
            elif p.intent == Intent.FOLLOW:
                self.follow = not self.compartment
                self.response = "Following enabled" if self.follow else "Cancel compartment first"
            else:
                self.disarm(now)
                self.compartment = p.intent.value.split("_")[1]
                self.response = f"Simulated {self.compartment} compartment selected"
