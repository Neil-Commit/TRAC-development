from __future__ import annotations

from .compartment_controller import CompartmentController, DisabledAccess
from .contracts import ActuatorFeedback, DrawerFeedback, HOLD, Intent, SupervisorDecision, VoiceIntent, WorkerHealth, State
from .command_state import CommandState
from .safety_policy import tracking_blocks, unhealthy
from .tag_recovery import PiRecovery, TagRecovery, TRACKING_LIMIT_S, RECOVERY_EXPIRY_S


class DecisionEngine:
    """Fail-closed supervisor. Only this decision can authorize virtual wheel motion."""

    def __init__(self, cfg, limits):
        self.cfg, self.limits = cfg, limits
        self.state = CommandState()
        controller = DisabledAccess if cfg.get("access") == "disabled" else CompartmentController
        self.drawers = controller(cfg["compartments"])
        self.samples, self.generations = {}, {}
        self.counter = 0
        self.was_ready = False
        self.pi = cfg.get("profile") in ("pi-sensors", "pi-uart")
        recovery = PiRecovery if self.pi else TagRecovery
        self.tag_recovery = recovery(cfg["tag_recovery"]) if cfg.get("tag_recovery") else None

    def reset(self, now: float) -> None:
        self.samples.clear()
        self.drawers.hold()
        self.state.disarm(now, "worker or actuator reset")
        self.was_ready = False
        if self.tag_recovery:
            self.tag_recovery.reset()

    def decide(self, events, health, faults, connected: bool, now: float,
               feedback: DrawerFeedback | ActuatorFeedback | None = None) -> SupervisorDecision:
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
            elif (name == "tracking" and sample.payload.bridge_session
                  and sample.payload.bridge_session != getattr(feedback, "bridge_session", 0)):
                blocks.append((name, "Tracking belongs to a previous Webots connection"))
            else:
                deadlines.append(sample.timestamp_monotonic + ttl)
        was_accessing = bool(self.drawers.compartment)
        issue = self.drawers.observe(feedback, now)
        recovery = self.tag_recovery
        if self.pi and recovery and not issue:
            try:
                recovery.observe(feedback, now)
            except ValueError as error:
                blocks.append(("localization", str(error)))
                recovery.reset()
        if issue:
            blocks.append(("drawers", issue))
        else:
            deadlines.append(feedback.timestamp + self.drawers.cfg["feedback_ttl_s"])
        ready = not blocks
        # Faults, emergency stops and generation changes always require rearming.
        tracking_health = health.get("tracking")
        wait_for_tracking = (self.cfg.get("resume_after_data_gap", False)
                             and not faults
                             and bool(blocks) and all(name == "tracking" for name, _ in blocks)
                             and tracking_health is not None
                             and tracking_health.state in (State.STARTING, State.HEALTHY, State.STALE)
                             and not self.drawers.compartment)
        transient_hold = wait_for_tracking or (self.cfg.get("resume_after_data_gap",False)
                          and not faults and not s.emergency
                          and not getattr(feedback,"fault",False)
                          and not getattr(self.drawers,"fault","")
                          and all(h.state in (State.HEALTHY,State.STALE) for h in health.values()))
        if (not ready or not self.was_ready) and not transient_hold:
            s.disarm(now, blocks[0][1] if blocks else "worker recovery")
        self.was_ready = ready
        drawer_deadline = min(deadlines)
        tracking_issues = []
        t = self.samples.get("tracking")
        if t:
            tracking_issues = list(tracking_blocks(t.payload, self.cfg["tag_id"], now,
                                                   allow_pose_search=self.cfg.get("allow_pose_search", True)))
            if self.pi and recovery:
                p, stamp = t.payload, t.timestamp_monotonic
                if now - stamp >= TRACKING_LIMIT_S:
                    tracking_issues.append(("tracking", "Waiting for fresh tracking"))
                eligible = recovery.eligible(p, stamp, now, self.cfg["tag_id"])
                if not eligible:
                    tracking_issues.append(("tracking", "Invalid or ambiguous Pi target"))
                if p.tag_visible and not p.stable_tag_pose:
                    tracking_issues.append(("association", "Waiting for stable tag and pose"))
                recovery.pending = (bool(tracking_issues) and ready and (s.follow or recovery.pending)
                                    and not recovery.exhausted and recovery.last_observed_position is not None
                                    and eligible)
                deadlines.append(stamp + TRACKING_LIMIT_S)
            if self.cfg.get("strict_rearm") and any(k != "navigation" for k, _ in tracking_issues):
                s.disarm(now, tracking_issues[0][1] or "tracking uncertain")
            blocks.extend(tracking_issues)
            deadlines.append(t.payload.pose_expires)
            if t.payload.reacquire_authorized:
                deadlines.append(t.payload.reacquire_expires)
        scan = self.samples.get("lidar")
        obstacle_stop = False
        if "lidar" in self.limits and scan:
            p = scan.payload
            if p.stop_required or p.closest_distance_m <= self.cfg["lidar"]["stop_distance_m"]:
                obstacle_stop = True
                blocks.append(("lidar", "obstacle stop"))
        conflict = bool(t and (t.payload.identity_conflict or t.payload.person_changed))
        drawers = self.drawers
        if was_accessing and not drawers.compartment:
            # Also reject FOLLOW audio captured before confirmation of closure.
            s.disarm(now)
        if drawers.compartment:
            s.follow = False
            s.follow_pending_until = 0.
        s.consume(voice, ready, now, self.limits["voice"], drawers, self.counter, conflict,
                  wait_for_tracking=wait_for_tracking)
        if s.follow_pending_until:
            if now >= s.follow_pending_until:
                s.follow_pending_until = 0.
                s.response = "FOLLOW expired while waiting for tracking"
            elif not blocks and not drawers.compartment:
                s.follow_pending_until = 0.
                s.follow = True
                s.response = "Following enabled"
        action = drawers.authorize(ready, conflict)
        status = tuple(drawers.status())
        compartment = drawers.compartment
        if self.pi and recovery:
            if not ready or obstacle_stop or any(e.payload.intent not in (Intent.FOLLOW, Intent.QUERY_STATUS) for e in voice):
                recovery.pending = False
                if recovery.exhausted:
                    recovery.reset()
            if recovery.pending:
                s.disarm(now, "Rotation only; new FOLLOW required")
        turning = self.pi and recovery and recovery.pending
        if recovery:
            if not s.follow and not turning and recovery.scan_not_before is None:
                recovery.reset()
            elif not (s.follow or turning) or not ready or obstacle_stop or compartment or action != HOLD or t is None:
                if s.emergency:
                    cause = "EMERGENCY_STOP"
                elif any(e.payload.intent in (Intent.STOP, Intent.CANCEL) for e in voice):
                    cause = "VOICE_STOP"
                elif not connected:
                    cause = "BRIDGE_DISCONNECTED"
                elif faults:
                    cause = "WORKER_FAULT"
                elif obstacle_stop:
                    cause = "OBSTACLE_STOP"
                elif compartment or action != HOLD:
                    cause = "COMPARTMENT_ACTIVE"
                elif t is None or now - t.timestamp_monotonic >= (RECOVERY_EXPIRY_S if self.pi else self.cfg["tracking_ttl_s"]):
                    cause = "TRACKING_EXPIRED"
                elif t.payload.bridge_session != getattr(feedback, "bridge_session", 0):
                    cause = "SESSION_CHANGED"
                elif self.pi and ready and not tracking_issues and t.payload.stable_tag_pose:
                    cause = "TARGET_REACQUIRED_NEW_FOLLOW_REQUIRED"
                else:
                    cause = "INPUT_UNAVAILABLE"
                recovery.interrupt(cause)
            else:
                p = t.payload
                verified = not tracking_issues and p.stable_tag_pose
                location = feedback
                if not self.pi:
                    from .localization.webots import chassis
                    location = chassis(feedback)
                result = recovery.update(p, t.timestamp_monotonic, verified, location, now, self.cfg["tag_id"])
                if result is not None:
                    mode, turn, reason, expiry = result
                    if self.pi and (recovery.exhausted or mode == "search_hold" and not recovery.scan_not_before):
                        recovery.pending = False
                    if turn:
                        expiry = min(drawer_deadline, expiry, t.timestamp_monotonic + TRACKING_LIMIT_S)
                    return SupervisorDecision(self.counter, bool(turn), 0., turn, reason, (), "", expiry,
                                              HOLD, status, mode, self.tag_recovery.scan_not_before,
                                              self.tag_recovery.last_observed_position, recovery.progress(now))
        if not s.follow:
            blocks.append(("stop", "STOP latched"))
        if compartment:
            blocks.append(("compartment", f"{compartment} drawer interlock"))
        if blocks:
            holding = (self.pi and recovery and recovery.outcome in ("held", "complete")
                       and ready and t and not t.payload.tag_visible and eligible
                       and now - stamp < TRACKING_LIMIT_S)
            return SupervisorDecision(self.counter, False, 0., 0., recovery.hold_reason if holding else blocks[0][1],
                                      tuple(dict.fromkeys(k for k, _ in blocks)), compartment,
                                      drawer_deadline if action != HOLD else now + .30, action, status,
                                      recovery="search_hold" if holding else "",
                                      last_observed_position=(self.tag_recovery.last_observed_position
                                                              if self.tag_recovery else None),
                                      recovery_progress=self.tag_recovery.progress(now) if self.tag_recovery else None)
        p = t.payload
        v, w = p.suggested_forward_mps, p.suggested_turn_rps
        return SupervisorDecision(self.counter, bool(v or w), v, w, p.reason, (), "", min(deadlines),
                                  HOLD, status, last_observed_position=(self.tag_recovery.last_observed_position
                                                                        if self.tag_recovery else None))
