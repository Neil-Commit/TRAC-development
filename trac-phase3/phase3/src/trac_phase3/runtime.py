from collections import deque
from queue import Queue, Empty, Full
from threading import Thread, Event, Lock
from time import monotonic, strftime
from .contracts import ActuatorCommand, State, VoiceIntent
from .arbiter import DecisionEngine
from .event_bus import EventBus
from .registry import build
from .wire import RADIUS, TRACK
from .geometry import differential_wheel_speeds


class SupervisorRuntime:
    def __init__(self, cfg, factory=build):
        self.workers, types, self.output = factory(cfg, Queue(1))
        self.bus = EventBus(types)
        self.engine = DecisionEngine(cfg, {k: w.ttl for k, w in self.workers.items()})
        self.done, self.wake, self.emergency = Event(), Event(), Event()
        self.requests = Queue(16)
        self.lock = Lock()
        self.journal = deque(maxlen=400)
        self.snapshot = None
        self.last_key = None
        self.last_log = 0.
        self.faults = {}
        self.preview = getattr(self.workers["tracking"], "preview", None)
        for worker in self.workers.values():
            worker.wake = self.wake

    def request(self, action):
        if action == "emergency":
            self.emergency.set()
        else:
            try:
                self.requests.put_nowait(action)
            except Full:
                self.emergency.set()
        self.wake.set()

    def start(self):
        self.output.connect()
        self.thread = Thread(target=self.run, daemon=True, name="supervisor")
        self.thread.start()

    def _log(self, source, message):
        with self.lock:
            self.journal.append((source, f"{strftime('%H:%M:%S')}  {message}"))

    def read(self):
        with self.lock:
            entries = list(self.journal)
            self.journal.clear()
            return self.snapshot, entries

    def _control(self):
        if self.emergency.is_set():
            self.emergency.clear()
            self.engine.state.emergency = True
            self.engine.reset(monotonic())
            self.output.stop()
            # A queued reset must never cancel a newer emergency.
            while True:
                try:
                    self.requests.get_nowait()
                except Empty:
                    return
        try:
            action = self.requests.get_nowait()
        except Empty:
            return
        self.output.stop()
        self.engine.reset(monotonic())
        if action == "reset":
            self.engine.state.emergency = False
        elif action in self.workers:
            worker = self.workers[action]
            worker.stop()
            self.bus.reset(action)
            self.faults.pop(action, None)
            worker.start()
            self._log(action, "Restarted. New FOLLOW required.")

    def tick(self):
        self._control()
        for worker in self.workers.values():
            for event in worker.poll_events():
                if getattr(event, "source", None) != worker.name:
                    self.faults[worker.name] = "Worker source mismatch"
                else:
                    self.bus.publish(event, monotonic())
        health = {key: worker.health() for key, worker in self.workers.items()}
        actuator = self.output.health()
        health["actuator"] = actuator
        events, faults = self.bus.drain()
        now = monotonic()
        d = self.engine.decide(events, health, {**faults, **self.faults}, actuator.state == State.HEALTHY, now)
        self.output.apply(ActuatorCommand.from_decision(d))
        state = self.engine.state
        for event in events:
            if isinstance(event.payload, VoiceIntent):
                self._log("voice", event.payload.intent.value)
                self._log("supervisor", f"{event.payload.intent.value} · {state.response}")
        t = self.engine.samples.get("tracking")
        rates = differential_wheel_speeds(d.forward_mps, d.turn_rps, RADIUS, TRACK)
        key = (d.reason, d.blocking_sources, d.motion_authorized, d.compartment,
               tuple(h.state for h in health.values()))
        if key != self.last_key or now - self.last_log >= 1:
            self.last_key, self.last_log = key, now
            for name, h in health.items():
                msg = h.state.value + " " + h.error
                if name == "tracking" and t:
                    msg += f"  tag {t.payload.tag_id}  {t.payload.status}  {t.payload.reason}"
                if name == "lidar" and name in self.engine.samples:
                    msg += f"  {self.engine.samples[name].payload.closest_distance_m:.2f} m"
                self._log(name, msg)
            self._log("supervisor", f"#{d.decision_id}  {d.reason}  [{', '.join(d.blocking_sources)}]  "
                      f"v {d.forward_mps:.2f}  w {d.turn_rps:.2f}  wheels {rates[0]:.2f}, {rates[1]:.2f} rad/s")
        with self.lock:
            self.snapshot = (d, health, dict(self.engine.samples), state.last_intent, state.response, rates,
                             state.emergency, self.bus.dropped)
        return d

    def run(self):
        try:
            for worker in self.workers.values():
                worker.start()
            while not self.done.is_set():
                self.wake.clear()
                self.tick()
                self.wake.wait(.025)
        except Exception as exc:
            self.output.stop()
            self.faults["supervisor"] = str(exc)
            self._log("supervisor", f"FAULT · stopped · {exc}")
            with self.lock:
                self.snapshot = None
        finally:
            self.output.stop()
            self.output.close()
            for worker in self.workers.values():
                try:
                    worker.stop()
                except Exception as exc:
                    self._log(worker.name, str(exc))

    def close(self):
        self.done.set()
        self.wake.set()
        self.thread.join(3 + 2 * len(self.workers))
