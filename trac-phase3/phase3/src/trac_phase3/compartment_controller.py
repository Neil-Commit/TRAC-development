"""Drawer requests and reported positions. The supervisor owns all authorization."""
from .contracts import (COMPARTMENTS, HOLD, OPEN_REQUESTS, DrawerAction, DrawerCommand,
                        DrawerStatus, Intent, number)


def validate_config(cfg):
    mapping = cfg["mapping"]
    if set(mapping) != set(COMPARTMENTS) or len(set(mapping.values())) != len(COMPARTMENTS):
        raise ValueError("Each compartment needs a distinct drawer")
    for key in ("travel_m", "speed_mps", "timeout_s", "feedback_ttl_s", "position_tolerance_m"):
        if not number(cfg[key]) or cfg[key] <= 0:
            raise ValueError(key)
    if (cfg["travel_m"] > cfg["max_travel_m"] or cfg["position_tolerance_m"] * 2 >= cfg["travel_m"]
            or cfg["feedback_ttl_s"] > .5 or cfg["timeout_s"] <= cfg["travel_m"] / cfg["speed_mps"]):
        raise ValueError("Invalid drawer travel, tolerance or timeout")


def valid_command(cmd, travel):
    if not isinstance(cmd, DrawerCommand) or not isinstance(cmd.action, DrawerAction):
        return False
    if type(cmd.action_id) is not int or not number(cmd.target_m):
        return False
    if cmd.action == DrawerAction.HOLD:
        return cmd == HOLD
    return (cmd.action_id > 0 and cmd.compartment in COMPARTMENTS
            and cmd.target_m == (travel if cmd.action == DrawerAction.OPEN else 0.))


def advance(position, target, distance):
    return position + max(-distance, min(distance, target - position))


class CompartmentController:
    def __init__(self, cfg):
        self.cfg = cfg
        self.travel = cfg["travel_m"]
        self.tolerance = cfg["position_tolerance_m"]
        self.feedback = None
        self.selected = ""
        self.fault = ""
        self.hold()

    def hold(self):
        self.pending = HOLD
        self.started = None
        self.authorized = False

    def reset(self):
        self.hold()
        self.selected = ""
        self.fault = ""
        self.feedback = None

    def observe(self, feedback, now):
        self.feedback = feedback
        if feedback is None or not number(feedback.timestamp) or not 0 <= now - feedback.timestamp < self.cfg["feedback_ttl_s"]:
            self.feedback = None
            self.hold()
            return "Drawer feedback missing or stale"
        positions = feedback.positions
        if (feedback.fault or type(feedback.stationary) is not bool or type(feedback.supported) is not bool
                or type(feedback.applied_id) is not int or feedback.applied_id < 0 or len(positions) != 3
                or any(not number(x) or not 0 <= x <= self.travel for x in positions)
                or sum(x > self.tolerance for x in positions) > 1
                or (not feedback.supported and any(positions))):
            self.fault = "Invalid drawer feedback"
        if self.fault:
            self.hold()
            return self.fault
        if self.pending != HOLD:
            cmd = self.pending
            i = COMPARTMENTS.index(cmd.compartment)
            if (not feedback.supported or any(x > self.tolerance for j, x in enumerate(positions) if j != i)):
                self.fault = "Drawer position mismatch"
            elif (self.authorized and feedback.applied_id == cmd.action_id
                  and abs(positions[i] - cmd.target_m) <= self.tolerance):
                self.hold()
            elif now - self.started >= self.cfg["timeout_s"]:
                self.fault = "Drawer movement timed out"
            elif self.authorized and not feedback.stationary:
                self.fault = "Robot moved during drawer operation"
        if self.fault:
            self.hold()
        return self.fault

    @property
    def compartment(self):
        if self.pending != HOLD:
            return self.pending.compartment
        if self.feedback is None or self.fault:
            return ""
        if not self.feedback.supported:
            return self.selected
        return next((k for k, x in zip(COMPARTMENTS, self.feedback.positions) if x > self.tolerance), "")

    def request(self, intent, now, action_id, conflict):
        name = OPEN_REQUESTS.get(intent)
        if name and conflict:
            return "Opening blocked by identity conflict"
        if not self.feedback.supported:
            self.selected = name or ""
            return f"Simulated {name} selected" if name else "Selection cleared"
        active = self.compartment
        if name and active and name != active:
            return f"Close {active} drawer first"
        if not name and not active:
            return "Drawers already closed"
        action = DrawerAction.OPEN if name else DrawerAction.CLOSE
        if self.pending.action == action:
            return "Drawer request already active"
        target = self.travel if name else 0.
        if (name and self.pending == HOLD
                and self.feedback.positions[COMPARTMENTS.index(name)] >= self.travel - self.tolerance):
            return f"{name} drawer already open"
        self.pending = DrawerCommand(action, name or active, action_id, target)
        self.started = now
        self.authorized = False
        return f"{name or active} {action.value} requested"

    def authorize(self, ready, conflict):
        if not ready or (conflict and self.pending.action == DrawerAction.OPEN):
            self.hold()
        if self.pending == HOLD:
            return HOLD
        # Require a new measurement after issuing the zero wheel command.
        if self.feedback.stationary and self.feedback.timestamp > self.started:
            self.authorized = True
            return self.pending
        return HOLD

    def status(self):
        for i, name in enumerate(COMPARTMENTS):
            if self.fault or self.feedback is None or not self.feedback.supported:
                state = "FAULT" if self.fault else "UNKNOWN" if self.feedback is None else "UNAVAILABLE"
                yield DrawerStatus(name, state, None)
                continue
            x = self.feedback.positions[i]
            if self.authorized and self.pending.compartment == name:
                state = "OPENING" if self.pending.action == DrawerAction.OPEN else "CLOSING"
            elif x <= self.tolerance:
                state = "CLOSED"
            elif x >= self.travel - self.tolerance:
                state = "OPEN"
            else:
                state = "HALTED"
            yield DrawerStatus(name, state, round(100 * x / self.travel))


class DisabledAccess:
    """Pi bench profiles have no powered access and no assumed closed sensors."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pending, self.selected, self.compartment = HOLD, "", ""
        self.sensors = {}

    def observe(self, feedback, now):
        from .contracts import ActuatorFeedback
        self.sensors = {}
        if (not isinstance(feedback, ActuatorFeedback) or not number(feedback.timestamp)
                or not 0 <= now - feedback.timestamp < self.cfg["feedback_ttl_s"]):
            return "Hardware feedback missing or stale"
        if feedback.fault or feedback.emergency or feedback.ir_blocked is True:
            return "Controller safety inhibit"
        if feedback.bench is not True or feedback.enabled is not False:
            return "Output-disabled bench controller required"
        for sensor in feedback.sensors:
            if sensor.name not in COMPARTMENTS or sensor.name in self.sensors:
                return "Invalid compartment feedback"
            self.sensors[sensor.name] = sensor
        if self.sensors and (len(self.sensors) != len(COMPARTMENTS)
                             or any(x.closed is not True for x in self.sensors.values())):
            return "Compartment closure unconfirmed"
        return ""

    def status(self):
        for name in COMPARTMENTS:
            sensor = self.sensors.get(name)
            state = "UNAVAILABLE" if not sensor else "UNKNOWN" if sensor.closed is None else (
                "CLOSED" if sensor.closed else "OPEN")
            yield DrawerStatus(name, state, None)

    def request(self, intent, now, action_id, conflict):
        return "Compartment actuation disabled"

    def hold(self):
        pass

    def reset(self):
        self.sensors.clear()

    def authorize(self, ready, conflict):
        return HOLD
