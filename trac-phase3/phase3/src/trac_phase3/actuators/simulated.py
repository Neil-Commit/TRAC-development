from time import monotonic
from ..contracts import ActuatorFeedback, ActuatorCommand, WorkerHealth, State, bounded, number, HOLD, COMPARTMENTS, DrawerFeedback
from ..compartment_controller import advance, valid_command


class Simulated:
    def __init__(self, cfg, frames):
        self.bench = cfg.get("access") == "disabled"
        self.settings = cfg["compartments"]
        self.positions = [0., 0., 0.]
        self.applied_id = 0
        self.last_tick = monotonic()
        self.connected = False
        self.stop()

    def connect(self):
        self.connected = True
        self.stop()

    def health(self):
        return WorkerHealth(State.HEALTHY if self.connected else State.STOPPED, monotonic())

    def feedback(self):
        if not self.connected:
            return None
        now = monotonic()
        cmd = self.command
        if self.bench:
            return ActuatorFeedback(now, 0, cmd.decision_id, True, False)
        drawer = cmd.drawer
        if drawer != HOLD and now < cmd.expires:
            i = COMPARTMENTS.index(drawer.compartment)
            distance = self.settings["speed_mps"] * (now - self.last_tick)
            self.positions[i] = advance(self.positions[i], drawer.target_m, distance)
            self.applied_id = drawer.action_id
        self.last_tick = now
        return DrawerFeedback(now, tuple(self.positions), not (cmd.forward_mps or cmd.turn_rps), self.applied_id)

    def apply(self, command):
        now = monotonic()
        if (not self.connected or not isinstance(command, ActuatorCommand)
                or type(command.decision_id) is not int or command.decision_id <= 0
                or not number(command.expires) or not now < command.expires <= now + .301
                or not valid_command(command.drawer, self.settings["travel_m"])
                or (command.drawer != HOLD and (command.forward_mps or command.turn_rps))
                or not bounded(command.forward_mps, command.turn_rps)):
            self.stop()
            return
        self.command = command

    def stop(self):
        self.command = ActuatorCommand(0, 0., 0., 0.)

    def close(self):
        self.stop()
        self.connected = False
