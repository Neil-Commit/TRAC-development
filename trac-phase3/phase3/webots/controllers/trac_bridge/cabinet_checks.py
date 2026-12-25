"""Opt-in checks on the Webots stepping thread for cabinet_trial.py."""
from time import monotonic
from trac_phase3.contracts import HOLD
from trac_phase3.wire import ZERO


class CabinetChecks:
    def __init__(self, robot):
        self.robot = robot
        self.started = monotonic()
        self.last = None
        self.lost = None
        self.online = False

    def observe(self, feedback, rates, command, link):
        current = rates != ZERO, command.action, command.compartment
        if current != self.last:
            print("WEBOTS", rates, command.action.value, command.compartment, feedback.positions, flush=True)
            self.last = current
        if rates != ZERO and (max(feedback.positions) > .002 or command != HOLD):
            self.robot.simulationQuit(1)
        if link.connected:
            self.online = True
            self.lost = None
        elif self.online:
            if self.lost is None:
                self.lost = monotonic(), feedback.positions
            if self.lost[1] != feedback.positions or rates != ZERO:
                self.robot.simulationQuit(1)
            elif monotonic() - self.lost[0] > .75:
                print("WEBOTS disconnect verified", feedback.positions, rates, flush=True)
                self.robot.simulationQuit(0)
        if monotonic() - self.started > 70:
            self.robot.simulationQuit(1)
