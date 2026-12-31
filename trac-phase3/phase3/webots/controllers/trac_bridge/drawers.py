"""Webots translation fields are read and written only on the stepping thread."""
from math import hypot
from trac_phase3.contracts import COMPARTMENTS, DrawerFeedback, HOLD, number
from trac_phase3.compartment_controller import advance, validate_config, valid_command
from trac_phase3.geometry import model_geometry

BODY = model_geometry()[1]
CLOSED_X = BODY["drawer_inset_m"] - BODY["length_m"] / 2
GREEN, BLUE, AMBER, RED = (0.06, .34, .01), (.01, .22, .95), (.92, .36, .01), (.95, .02, .01)


class Drawers:
    def __init__(self, robot, cfg):
        validate_config(cfg)
        if cfg["travel_m"] > .27 or set(cfg["mapping"].values()) != {
                "TOP_DRAWER", "MIDDLE_DRAWER", "BOTTOM_DRAWER"}:
            raise ValueError("Invalid Webots cabinet geometry")
        self.cfg = cfg
        self.body = robot.getSelf()
        self.robot = robot
        self.last_motion = robot.getTime()
        names = [cfg["mapping"][key] for key in COMPARTMENTS]
        nodes = [robot.getFromDef(name) for name in names]
        self.supported = self.body.getField("model").getSFString() == "TRAC cabinet" or any(nodes)
        self.fields, self.lights = [], []
        self.colors = [None] * 3
        self.applied = 0
        if self.supported:
            if not all(nodes):
                raise ValueError("Incomplete TRAC cabinet")
            for name, node in zip(names, nodes):
                self.fields.append(node.getField("translation"))
                self.lights.append(robot.getFromDef(name + "_LIGHT").getField("emissiveColor"))

    def measure(self, stamp):
        velocity = self.body.getVelocity()
        now = self.robot.getTime()
        if not (hypot(*velocity[:3]) < .01 and hypot(*velocity[3:]) < .03):
            self.last_motion = now
        still = now - self.last_motion >= .16
        if not self.supported:
            return DrawerFeedback(stamp, stationary=still, supported=False)
        positions = tuple(round(CLOSED_X - f.getSFVec3f()[0], 7) for f in self.fields)
        fault = (any(not number(x) or not 0 <= x <= self.cfg["travel_m"] for x in positions)
                 or sum(x > self.cfg["position_tolerance_m"] for x in positions) > 1)
        return DrawerFeedback(stamp, positions, still, self.applied, fault)

    def step(self, feedback, command, dt):
        travel = self.cfg["travel_m"]
        tol = self.cfg["position_tolerance_m"]
        if not valid_command(command, travel):
            raise ValueError("Invalid drawer target")
        if not self.supported:
            return command == HOLD
        moving = command != HOLD
        for i, (field, x) in enumerate(zip(self.fields, feedback.positions)):
            active = command.compartment == COMPARTMENTS[i]
            if active and not feedback.fault and feedback.stationary:
                if any(y > tol for j, y in enumerate(feedback.positions) if j != i):
                    return False
                next_x = advance(x, command.target_m, self.cfg["speed_mps"] * dt)
                if abs(next_x - command.target_m) <= tol:
                    next_x = command.target_m
                xyz = field.getSFVec3f()
                xyz[0] = CLOSED_X - next_x
                field.setSFVec3f(xyz)
                self.applied = command.action_id
            color = RED if feedback.fault else AMBER if active else (
                GREEN if x <= tol else BLUE if x >= travel - tol else AMBER)
            if color != self.colors[i]:
                self.lights[i].setSFColor(list(color))
                self.colors[i] = color
        # Independent local interlock against a late wheel reply.
        return not moving and not feedback.fault and max(feedback.positions) <= tol
