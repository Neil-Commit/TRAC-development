from time import monotonic
from ..contracts import ActuatorCommand, WorkerHealth, State, bounded, number


class Simulated:
    def __init__(self, cfg, frames):
        self.connected = False
        self.stop()

    def connect(self):
        self.connected = True
        self.stop()

    def health(self):
        return WorkerHealth(State.HEALTHY if self.connected else State.STOPPED, monotonic())

    def apply(self, command):
        now = monotonic()
        if (not self.connected or not isinstance(command, ActuatorCommand)
                or type(command.decision_id) is not int or command.decision_id <= 0
                or not number(command.expires) or not now < command.expires <= now + .301
                or not bounded(command.forward_mps, command.turn_rps)):
            self.stop()
            return
        self.command = command

    def stop(self):
        self.command = ActuatorCommand(0, 0., 0., 0.)

    def close(self):
        self.stop()
        self.connected = False
