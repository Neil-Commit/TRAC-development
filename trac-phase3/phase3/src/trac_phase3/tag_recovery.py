"""Rotation-only recovery using camera observations and measured chassis yaw."""
from dataclasses import replace
from math import atan2, cos, degrees, dist, pi, radians, remainder, sin

from .contracts import LastObservedPosition, RecoveryProgress, number
from .localization.odometry import Odometry


SWEEP_BRAKING_MARGIN_DEG = 4
HEADING_TOLERANCE_RAD = radians(1)
TRACKING_LIMIT_S = .35
LOCALIZATION_LIMIT_S = .25
RECOVERY_EXPIRY_S = .50


def project_lop(observation, stamp, camera_forward_m):
    point = LastObservedPosition(observation.tag_id, stamp, None, None, observation.distance_m,
                                 observation.angle_deg, observation.association_confidence)
    return locate(point, observation.capture_pose, camera_forward_m)


def locate(point, pose, camera_forward_m):
    x, y, yaw = pose
    # Image bearing increases to the right, while ENU yaw increases to the left.
    bearing = yaw - radians(point.bearing_deg)
    return replace(point, x_m=x + camera_forward_m*cos(yaw) + point.range_m*cos(bearing),
                   y_m=y + camera_forward_m*sin(yaw) + point.range_m*sin(bearing))


class TagRecovery:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.last_observed_position = None
        self.last_seen = None
        self.last_error = None
        self.side = -1
        self.centering = False
        self._clear_sweep()

    def _clear_sweep(self):
        self.scan_not_before = None
        self.started = None
        self.start_heading = None
        self.sweep_targets = ()
        self.scan_leg = 0
        self.last_yaw = None
        self.travel = 0.
        self.exhausted = False
        self.hold_reason = "Tag search ended; waiting for verified target"
        self.outcome = "idle"
        self.cause = ""
        self.paused = None
        self.pauses = self.fresh = 0
        self.spent = 0.
        self.reference = None
        self.session = None
        self.reverse = 0.
        self.direction = 0

    def progress(self, now):
        target = self.sweep_targets[self.scan_leg] if self.scan_leg < len(self.sweep_targets) else None
        remaining = None if self.started is None else max(0., self.started + self.cfg["timeout_s"] - now)
        return RecoveryProgress(self.outcome, self.cause, self.scan_leg, degrees(self.travel),
                                None if self.start_heading is None else degrees(self.start_heading),
                                None if target is None else degrees(remainder(target, 2*pi)),
                                remaining, self.pauses, self.fresh)

    def interrupt(self, cause):
        if self.exhausted:
            return
        if self.scan_not_before is None:
            self.reset()
            return
        self.last_observed_position = self.last_seen = self.last_error = None
        self.scan_not_before = self.paused = None
        self._finish("cancelled", cause, "Search cancelled: " + cause.replace("_", " ").lower())

    def _finish(self, outcome, cause, reason):
        self.exhausted = True
        self.outcome, self.cause, self.hold_reason = outcome, cause, reason

    def _pause(self, p, stamp, feedback, now, delay):
        cfg = self.cfg
        if self.paused is None:
            if self.pauses >= cfg["pause_limit"]:
                self.interrupt("PAUSE_LIMIT")
                return
            self.paused = now
            self.pauses += 1
            self.fresh = 0
            self.outcome, self.cause = "paused", delay
            self.resume_seq, self.resume_stamp = p.frame_seq, stamp
        elapsed = now - self.paused
        if elapsed >= cfg["pause_s"] or self.spent + elapsed >= cfg["pause_total_s"]:
            self.interrupt("PAUSE_TIMEOUT")
            return
        if p.tag_visible and not p.stable_tag_pose:
            self.interrupt("UNVERIFIED_TAG")
            return
        if now - feedback.timestamp < LOCALIZATION_LIMIT_S:
            yaw, xy = self.reference
            if (abs(remainder(feedback.yaw_rad - yaw, 2*pi)) > radians(cfg["pause_yaw_deg"])
                    or dist(feedback.position_xy, xy) > cfg["pause_drift_m"]):
                self.interrupt("CHASSIS_MOVED")
                return
        if delay:
            self.fresh = 0
            self.cause = delay
            self.resume_seq, self.resume_stamp = p.frame_seq, stamp
        elif (stamp > max(self.paused, self.resume_stamp) and p.frame_seq > self.resume_seq
              and feedback.timestamp > self.paused):
            self.fresh += 1
            self.resume_seq, self.resume_stamp = p.frame_seq, stamp
        if self.fresh >= cfg["resume_frames"]:
            self.spent += elapsed
            self.paused = None
            self.fresh = 0
            self.outcome, self.cause = "active", ""

    def _measure(self, yaw):
        change = remainder(yaw - self.last_yaw, 2*pi)
        self.last_yaw = yaw
        self.travel += abs(change)
        self.reverse = max(0., self.reverse - self.direction * change)
        if self.travel >= radians(self.cfg["max_degrees"] - SWEEP_BRAKING_MARGIN_DEG):
            self._finish("exhausted", "ROTATION_LIMIT", "Scan reached rotation limit; holding at current heading")
        elif self.reverse > radians(self.cfg["pause_yaw_deg"]):
            self.interrupt("UNEXPECTED_ROTATION")

    def _center(self, p, error, feedback, now):
        if self.scan_not_before is not None and self.started is None and now < self.scan_not_before:
            return "search_wait", 0., "Tag reappeared; holding for verified wearer", now + .12
        deadband = p.center_deadband if .03 <= p.center_deadband <= .3 else .10
        threshold = max(.03, deadband - .03) if self.centering else deadband
        self.centering = abs(error) > threshold
        if not self.centering:
            return "centering", 0., "Tag centered; waiting for valid pose", now + .12
        cap = self.cfg["center_rate_rps"]
        rate = max(-cap, min(cap, -.85 * error))
        expiry = now + .12
        if self.started is not None:
            self.direction = 1 if rate > 0 else -1
            expiry = min(expiry, feedback.timestamp + LOCALIZATION_LIMIT_S, self.started + self.cfg["timeout_s"])
        return "centering", rate, "Centering visible tag; forward motion held", expiry

    def update(self, p, stamp, verified, feedback, now, tag_id):
        """Return (mode, turn rate, reason, deadline), or defer to normal tracking."""
        delay = ""
        if now - stamp >= TRACKING_LIMIT_S:
            delay = "TRACKING_DELAY"
        fault = ""
        if not p.frame_seq and self.scan_not_before is None and not self.exhausted:
            self.reset()
            return None
        if not p.frame_seq:
            fault = "CAMERA_UNAVAILABLE"
        elif p.identity_conflict or p.person_changed:
            fault = "IDENTITY_CONFLICT"
        elif (not p.bridge_session or p.bridge_session != getattr(feedback, "session", getattr(feedback, "bridge_session", 0))
              or self.session is not None and self.session != p.bridge_session):
            fault = "SESSION_CHANGED"
        elif p.tag_visible and p.tag_id != tag_id:
            fault = "WRONG_TAG"
        elif now - stamp >= RECOVERY_EXPIRY_S:
            fault = "TRACKING_EXPIRED"
        if fault:
            self.interrupt(fault)
            return "search_hold", 0., self.hold_reason if self.exhausted else fault, now + .12
        if p.ambiguous or p.num_people > 1:
            if self.scan_not_before is not None:
                self.interrupt("MULTIPLE_PEOPLE" if p.num_people > 1 else "AMBIGUOUS")
            if p.person_verified:
                return "search_hold", 0., "Ambiguous target; holding", now + .12
            return None

        visible = p.tag_visible and p.tag_id == tag_id
        yaw = getattr(feedback, "yaw_rad", None)
        xy = getattr(feedback, "position_xy", None)
        localized = number(yaw) and xy is not None and len(xy) == 2 and all(map(number, xy))
        localization_fresh = localized and 0 <= now - feedback.timestamp < LOCALIZATION_LIMIT_S
        if self.scan_not_before is not None and visible and number(p.distance_m) and p.distance_m < self.cfg["min_range_m"]:
            self.interrupt("MINIMUM_RANGE")
            return "search_hold", 0., self.hold_reason, now + .12
        if self.scan_not_before is not None and not self.exhausted:
            if not localized:
                self.interrupt("LOCALIZATION_INVALID")
            elif self.started is not None and now >= self.started + self.cfg["timeout_s"]:
                self._finish("exhausted", "SEARCH_TIMEOUT", "Scan timed out; holding at current heading")
            else:
                if not localization_fresh:
                    delay = "LOCALIZATION_DELAY"
                if self.started is not None and localization_fresh:
                    self._measure(yaw)
                if not self.exhausted and (delay or self.paused is not None):
                    self._pause(p, stamp, feedback, now, delay)
                    if self.paused is not None and not self.exhausted:
                        why = self.cause.replace("_", " ").lower()
                        return "search_paused", 0., f"Paused: {why} ({self.fresh}/{self.cfg['resume_frames']})", now + .12
                if not self.exhausted:
                    self.reference = yaw, xy
        if delay and not self.exhausted:
            return "search_hold", 0., "Waiting for fresh tracking", now + .12
        if verified and visible and not delay:
            self._clear_sweep()
            if p.capture_pose is not None and (self.last_observed_position is None
                                               or stamp > self.last_observed_position.captured):
                self.last_observed_position = project_lop(p, stamp, self.cfg["camera_forward_m"])
        if self.exhausted:
            return "search_hold", 0., self.hold_reason, now + .12

        usable = (visible and number(p.center_error) and abs(p.center_error) <= 1
                  and number(p.distance_m) and p.distance_m >= self.cfg["min_range_m"])
        if usable:
            error = p.center_error
            if self.last_seen != stamp:
                predicted = error
                if self.last_seen is not None and 0 < stamp - self.last_seen < .3 and abs(error) < .12:
                    predicted += max(-.2, min(.2, .15 * (error - self.last_error) / (stamp - self.last_seen)))
                if abs(predicted) >= .04:
                    self.side = -1 if predicted > 0 else 1
                self.last_seen, self.last_error = stamp, error
            if verified:
                self.centering = False
                return None
            return self._center(p, error, feedback, now)

        self.centering = False
        if visible:
            if number(p.distance_m) and p.distance_m < self.cfg["min_range_m"]:
                self.last_seen = self.last_error = None
            return None
        if self.started is None:
            if self.scan_not_before is None:
                if (self.last_observed_position is None or self.last_seen is None
                        or not 0 <= now - self.last_seen <= self.cfg["last_seen_s"]):
                    return None
                self.scan_not_before = now + self.cfg["wait_s"]
                self.reference = yaw, xy
                self.session = p.bridge_session
                self.outcome = "active"
            if not localization_fresh:
                self.interrupt("LOCALIZATION_INVALID")
                return "search_hold", 0., "Tag search cancelled; chassis localization unavailable", now + .12
            if now < self.scan_not_before:
                return "search_wait", 0., "Tag lost; waiting before scan", now + .12
            self.started, self.start_heading, self.last_yaw = now, yaw, yaw
            lop = self.last_observed_position
            bearing = remainder(atan2(lop.y_m - xy[1], lop.x_m - xy[0]) - yaw, 2 * pi)
            first_side = self.side if abs(bearing) < radians(4) else (1 if bearing > 0 else -1)
            offset = first_side * radians(self.cfg["sweep_degrees"])
            self.sweep_targets = (yaw + offset, yaw - offset, yaw)

        error = remainder(self.sweep_targets[self.scan_leg] - yaw, 2 * pi)
        if abs(error) <= HEADING_TOLERANCE_RAD:
            self.scan_leg += 1
            if self.scan_leg == len(self.sweep_targets):
                self._finish("complete", "SEARCH_COMPLETE", "Returned to scan start; holding for verified target")
                return "search_hold", 0., self.hold_reason, now + .12
            error = remainder(self.sweep_targets[self.scan_leg] - yaw, 2 * pi)
        rate = min(self.cfg["search_rate_rps"], max(.06, 2. * abs(error)))
        rate = rate if error > 0 else -rate
        self.direction = 1 if rate > 0 else -1
        if self.scan_leg == 2:
            mode, reason = "search_return", "Returning to the heading before the scan"
        else:
            side = "left" if rate > 0 else "right"
            progress = int(degrees(self.travel) // 5) * 5
            mode, reason = "search", f"Searching {side} for tag ({progress}° swept)"
        expiry = min(now + .12, feedback.timestamp + LOCALIZATION_LIMIT_S, self.started + self.cfg["timeout_s"])
        return mode, rate, reason, expiry


class PiRecovery(TagRecovery):
    """Keep permission for a bounded turn separate from permission to advance."""

    def reset(self):
        self.odometry = Odometry()
        self.controller = None
        self.pending = False
        super().reset()

    def observe(self, feedback, now):
        if self.controller is not None and self.controller != feedback.session:
            raise ValueError("LOCALIZATION_SESSION_CHANGED")
        self.controller = feedback.session
        if feedback.localization is not None:
            self.odometry.observe(feedback.localization, feedback.session, now)
        elif self.odometry.samples:
            raise ValueError("LOCALIZATION_UNAVAILABLE")

    def eligible(self, p, stamp, now, tag_id):
        if (p.frame_seq <= 0 or p.identity_conflict or p.person_changed or p.ambiguous
                or p.num_people > 1 or p.bridge_session or p.capture_pose is not None
                or not 0 <= now - stamp < RECOVERY_EXPIRY_S):
            return False
        if p.tag_visible:
            return (p.tag_id == tag_id and number(p.distance_m) and p.distance_m >= self.cfg["min_range_m"]
                    and number(p.angle_deg) and number(p.center_error) and abs(p.center_error) <= 1)
        return p.tag_id is None and not p.person_verified and self.last_observed_position is not None

    def update(self, p, stamp, verified, feedback, now, tag_id):
        sample = feedback.localization
        if not self.eligible(p, stamp, now, tag_id):
            self.reset()
            return None
        if sample is not None and self.cfg["camera_forward_m"] is not None:
            capture = self.odometry.at_capture(stamp) if p.tag_visible else None
            p = replace(p, bridge_session=sample.session, capture_pose=capture)
            if capture is not None or not p.tag_visible or not verified:
                if not p.tag_visible and self.last_observed_position.x_m is None:
                    point = self.last_observed_position
                    aligned = self.odometry.at_capture(point.captured)
                    if (aligned is None or self.scan_not_before is not None
                            or now-point.captured > self.cfg["last_seen_s"]):
                        return self._wait(now)
                    self.last_observed_position = locate(point, aligned, self.cfg["camera_forward_m"])
                return super().update(p, stamp, verified, sample, now, tag_id)
        if now - stamp >= TRACKING_LIMIT_S:
            return "search_hold", 0., "Waiting for fresh tracking", now + .12
        if not p.tag_visible:
            return self._wait(now)
        if verified:
            self._clear_sweep()
            self.last_seen, self.last_error = stamp, p.center_error
            self.centering = False
            self.last_observed_position = LastObservedPosition(
                tag_id, stamp, None, None, p.distance_m, p.angle_deg, p.association_confidence)
            return None
        return self._center(p, p.center_error, feedback, now)

    def _wait(self, now):
        if self.scan_not_before is None:
            if now - self.last_observed_position.captured > self.cfg["last_seen_s"]:
                self.interrupt("LOP_EXPIRED")
                return "search_hold", 0., "Last observation expired", now + .12
            self.scan_not_before = now + self.cfg["wait_s"]
            self.outcome = "active"
        if now < self.scan_not_before:
            return "search_wait", 0., "Tag lost; waiting before scan", now + .12
        if self.odometry.samples and self.cfg["camera_forward_m"] is not None:
            self._finish("held", "NO_LOCALIZATION", "LOCALIZATION_UNSYNCHRONIZED · holding for a new FOLLOW")
        else:
            self._finish("held", "NO_LOCALIZATION", "No measured localization; holding for a new FOLLOW")
        return "search_hold", 0., self.hold_reason, now + .12
