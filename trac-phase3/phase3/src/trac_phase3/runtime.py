from collections import deque
from queue import Queue, Empty, Full
from threading import Thread, Event, Lock
from time import monotonic, strftime
from .contracts import ActuatorCommand, State, VoiceIntent
from .arbiter import DecisionEngine
from .event_bus import EventBus
from .registry import build
from .geometry import differential_wheel_speeds
from .motion_trace import motion_trace


class SupervisorRuntime:
    def __init__(self, cfg, factory=build):
        self.workers, types, self.output = factory(cfg, Queue(1))
        self.cfg = cfg
        self.feedback = None
        self.last_tick = 0.
        self.max_gap = 0.
        self.timing = {}
        self.metrics = deque(maxlen=512) if cfg.get("benchmark") else None
        self.bus = EventBus(types)
        self.engine = DecisionEngine(cfg, {k: w.ttl for k, w in self.workers.items()})
        self.done, self.wake, self.emergency = Event(), Event(), Event()
        self.requests = Queue(16)
        self.lock = Lock()
        self.journal = deque(maxlen=400)
        self.snapshot = None
        self.last_key = None
        self.last_motion_trace = None
        self.last_recovery_key = None
        self.logged_scan_wait = None
        self.drawer_log = {}
        self.pending_drawer = None
        self.last_response = ""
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

    def _log_recovery(self, decision):
        mode = decision.recovery
        direction = "left" if decision.turn_rps > 0 else "right"
        progress = decision.recovery_progress
        key = (mode, decision.scan_not_before, direction if mode == "search" else None,
               progress.cause if progress else "")
        previous = self.last_recovery_key
        if key == previous:
            return
        self.last_recovery_key = key
        if mode == "search_paused":
            self._log("recovery", decision.reason)
        elif progress and progress.outcome == "cancelled":
            self._log("recovery", "LOP cancelled · " + progress.cause)
        elif mode == "search_wait" and decision.scan_not_before != self.logged_scan_wait:
            lop = decision.last_observed_position
            hold = self.cfg["tag_recovery"]["wait_s"]
            self.logged_scan_wait = decision.scan_not_before
            position = lop.label() if lop.x_m is None else f"X {lop.x_m:.2f}, Y {lop.y_m:.2f} m"
            self._log("recovery", f"LOP locked at {position} · hold {hold:.1f} s")
        elif mode == "search":
            reversed_leg = progress.leg == 1 if progress else previous and previous[:2] == key[:2]
            action = "LOP scan reversed" if reversed_leg else "LOP scan"
            self._log("recovery", f"{action} {direction} · in place")
        elif mode == "search_return":
            self._log("recovery", "LOP scan returning to original heading")
        elif mode == "search_hold":
            self._log("recovery", decision.reason)

    def read(self):
        with self.lock:
            entries = list(self.journal)
            self.journal.clear()
            return self.snapshot, entries

    def _control(self):
        if self.emergency.is_set():
            self.emergency.clear()
            self.engine.state.emergency = True
            if self.engine.tag_recovery and self.engine.tag_recovery.scan_not_before is not None:
                self._log("recovery", "LOP cancelled · EMERGENCY_STOP")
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
        if self.engine.tag_recovery and self.engine.tag_recovery.scan_not_before is not None:
            self._log("recovery", "LOP cancelled · WORKER_RESET")
        self.engine.reset(monotonic())
        if isinstance(action, tuple) and len(action) == 2 and action[0] == "microphone":
            worker = self.workers["voice"]
            worker.stop()
            self.cfg["microphone"] = action[1]
            worker.cfg["microphone"] = action[1]
            self.bus.reset("voice")
            self.faults.pop("voice", None)
            worker.start()
            self._log("voice", f"Microphone changed to device {action[1]}")
            self._log("supervisor", "Microphone changed. New FOLLOW required.")
        elif action == "reset":
            self.engine.state.emergency = False
            self.engine.drawers.reset()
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
        feedback = self.output.feedback()
        self.feedback = feedback
        events, faults = self.bus.drain()
        now = monotonic()
        gap = now - self.last_tick if self.last_tick else 0.
        if self.last_tick:
            self.max_gap = max(self.max_gap, now - self.last_tick)
        self.last_tick = now
        d = self.engine.decide(events, health, {**faults, **self.faults}, actuator.state == State.HEALTHY, now, feedback)
        self.output.apply(ActuatorCommand.from_decision(d))
        applied = monotonic()
        odometry = getattr(self.engine.tag_recovery, "odometry", None)
        self.timing = dict(gap_ms=gap*1000, decision_ms=(applied-now)*1000,
                           localization=getattr(odometry, "method", None),
                           offset_ms=getattr(odometry, "offset_ms", None))
        before = self.last_recovery_key
        self._log_recovery(d)
        if before != self.last_recovery_key and self.engine.tag_recovery:
            t = self.engine.samples.get("tracking")
            p = t.payload if t else None
            motion_trace("recovery", decision=d.decision_id, previous=before, current=self.last_recovery_key,
                         progress=d.recovery_progress, frame=p.frame_seq if p else None,
                         tracking_age=now-t.timestamp_monotonic if t else None,
                         processing_ms=p.processing_ms if p else None,
                         delivery_ms=p.delivery_ms if p else None, queue_ms=p.queue_ms if p else None,
                         missed=p.frame_gap if p else None, timing=self.timing,
                         pose_age=now-p.pose_expires+self.workers["tracking"].pose_ttl
                         if p and p.pose_expires and hasattr(self.workers["tracking"], "pose_ttl") else None, gap=gap,
                         feedback_age=now-feedback.timestamp if feedback else None,
                         yaw=getattr(feedback,"yaw_rad",None), session=getattr(feedback,"bridge_session",None),
                         reason=d.reason, v=d.forward_mps, w=d.turn_rps)
        if self.metrics is not None:
            row = dict(t=now, **self.timing, decision=d.decision_id, motion=d.motion_authorized,
                       blocked=d.blocking_sources, drops=self.bus.dropped,
                       feedback_ms=(now-feedback.timestamp)*1000 if feedback else None,
                       ack=getattr(feedback, "acknowledged", None))
            for event in events:
                age = (now-event.timestamp_monotonic)*1000
                if event.source == "tracking" and hasattr(event.payload, "frame_seq"):
                    obs = event.payload
                    ttl = self.cfg.get("pose_settings", {}).get("max_pose_age_s")
                    if obs.pose_submitted is not None and obs.pose_ready is not None:
                        row["pose_latency_ms"] = (obs.pose_ready-obs.pose_submitted)*1000
                    row.update(frame=obs.frame_seq, capture_ms=age, tracking_ms=obs.processing_ms,
                               missed=obs.frame_gap, interval_ms=obs.interval_ms, delivery_ms=obs.delivery_ms,
                               queue_ms=obs.queue_ms, decode_ms=obs.decode_ms,
                               dispatch_ms=(now-obs.published)*1000 if obs.published is not None else None,
                               pose_frame=obs.pose_frame, pose_capture=obs.pose_capture,
                               pose_submitted=obs.pose_submitted, pose_ready=obs.pose_ready,
                               pose_age_ms=(now-obs.pose_expires+ttl)*1000 if ttl and obs.pose_expires else None,
                               inference_ms=obs.pose_ms, pose_count=obs.pose_completed,
                               pose_dropped=obs.pose_dropped, verified=obs.person_verified,
                               tag_method=obs.tag_method, tag_ms=obs.tag_ms, retry_deferred=obs.retry_deferred,
                               tag_visible=obs.tag_visible, recovery=d.recovery, tracking_state=obs.tracking_state)
                elif isinstance(event.payload, VoiceIntent):
                    row.update(intent=event.payload.intent.value, audio_block_ms=age)
            self.metrics.append(row)
        state = self.engine.state
        for event in events:
            if isinstance(event.payload, VoiceIntent):
                motion_trace("voice intent", intent=event.payload.intent.value, stamp=event.timestamp_monotonic,
                             follow=state.follow, response=state.response, decision=d.decision_id)
                self._log("voice", event.payload.intent.value)
                self._log("supervisor", f"{event.payload.intent.value} · {state.response}")
        if state.response != self.last_response:
            if not any(isinstance(e.payload, VoiceIntent) for e in events):
                self._log("supervisor", state.response)
            self.last_response = state.response
        pending = self.engine.drawers.pending
        if pending.compartment and pending != self.pending_drawer and not d.drawer.compartment:
            self._log("supervisor", f"{pending.compartment} waiting for stationary confirmation")
        self.pending_drawer = pending
        for item in d.drawers:
            previous = self.drawer_log.get(item.name)
            bucket = item.percent // 25 if item.percent is not None else None
            key = item.state, bucket
            if previous != key:
                self.drawer_log[item.name] = key
                value = f" {item.percent}%" if item.percent is not None else ""
                message = f"{item.name} drawer {item.state}{value}"
                self._log("actuator", message)
                if not previous or previous[0] != item.state:
                    self._log("supervisor", message)
        t = self.engine.samples.get("tracking")
        obs = t.payload if t else None
        trace_key = (state.follow, obs.status if obs else None, d.blocking_sources,
                     d.motion_authorized, (d.forward_mps > 0, d.turn_rps > 0, d.turn_rps < 0))
        if trace_key != self.last_motion_trace:
            self.last_motion_trace = trace_key
            motion_trace("arbiter", decision=d.decision_id, follow=state.follow, target=trace_key[1],
                         blockers=d.blocking_sources, reason=d.reason,
                         v=d.forward_mps, w=d.turn_rps, expires=d.expires)
        geometry = self.cfg.get("wheel_geometry")
        rates = (differential_wheel_speeds(d.forward_mps, d.turn_rps, **geometry)
                 if geometry and self.cfg["actuator"] == "webots" else None)
        wheel_text = f"  wheels {rates[0]:.2f}, {rates[1]:.2f} rad/s" if rates else ""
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
                      f"v {d.forward_mps:.2f}  w {d.turn_rps:.2f}{wheel_text}")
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
