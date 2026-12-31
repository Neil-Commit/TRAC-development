"""Position the actor and occluding wall for the rendered recovery trial."""
from math import atan2, cos, sin
from trac_phase3.geometry import model_geometry


def panel_gap(x, y, yaw, length, width, panel):
    px, py, dx, dy = panel
    x, y = x-px, y-py
    c, s = cos(yaw), sin(yaw)
    a, b = length/2, width/2
    return max(abs(x) - dx/2 - a*abs(c) - b*abs(s),
               abs(y) - dy/2 - a*abs(s) - b*abs(c),
               abs(x*c+y*s) - a - (dx*abs(c)+dy*abs(s))/2,
               abs(y*c-x*s) - b - (dx*abs(s)+dy*abs(c))/2)


class RecoveryTrialScene:
    def __init__(self, robot):
        self.body = robot.getSelf()
        actor = robot.getFromDef("MECHANIC")
        self.actor = actor.getField("translation")
        self.actor_rotation = actor.getField("rotation")
        wall = robot.getFromDef("BACK_WALL")
        self.wall = wall.getField("translation")
        self.wall_rotation = wall.getField("rotation")
        self.original_wall = self.wall.getSFVec3f(), self.wall_rotation.getSFRotation()
        self.mode = None

    def local(self, forward, left, height=0.):
        x, y, _ = self.origin
        c, s = cos(self.yaw), sin(self.yaw)
        return [x + c * forward - s * left, y + s * forward + c * left, height]

    def update(self, mode, time):
        if mode != self.mode:
            self.mode, self.started = mode, time
            self.origin = self.body.getPosition()
            rotation = self.body.getOrientation()
            self.yaw = atan2(rotation[3], rotation[0])
            if mode == "occlude":
                self.wall.setSFVec3f(self.local(1.2, 0., 1.5))
                self.wall_rotation.setSFRotation([0., 0., 1., self.yaw])
            else:
                self.wall.setSFVec3f(self.original_wall[0])
                self.wall_rotation.setSFRotation(self.original_wall[1])
                self.actor_rotation.setSFRotation([0., 0., 1., self.yaw])
            if mode in ("close_left", "close_right"):
                self.actor.setSFVec3f(self.local(1.0, .34 if mode == "close_left" else -.34))
            elif mode == "ahead":
                self.actor.setSFVec3f(self.local(2.35, 0.))
        if mode == "return":
            self.actor.setSFVec3f(self.local(max(2.4, 2.8 - .10 * (time - self.started)), 0.))
        if mode == "corner":
            elapsed = time - self.started
            self.actor.setSFVec3f(self.local(2.25 + min(elapsed, .5) * .4,
                                             min(max(0., elapsed - .5) * .42, 1.25)))


class BlindCornerScene(RecoveryTrialScene):
    """Mirrored L-shaped occluders with a physically clear path for the mechanic."""

    def __init__(self, robot, side, evidence):
        super().__init__(robot)
        self.sign = 1 if side == "left" else -1
        self.robot = robot
        self.evidence = evidence
        self.origin = self.body.getPosition()
        rotation = self.body.getOrientation()
        self.yaw = atan2(rotation[3], rotation[0])
        x, y, _ = self.origin
        self.panels = ((1.72, self.sign * .62, 1.80, .08), (.86, self.sign * 1.14, .08, 1.04))
        self.minimum_gap = float("inf")
        solids = []
        for forward, left, length, width in self.panels:
            size = f"{length} {width} 3"
            solids.append(f"""Solid {{
              translation {forward} {left} 1.5
              children [ Shape {{
                appearance PBRAppearance {{ baseColor .64 .65 .68 roughness .9 }}
                geometry Box {{ size {size} }}
              }} ]
              boundingObject Box {{ size {size} }}
            }}""")
        children = robot.getRoot().getField("children")
        children.importMFNodeFromString(
            -1, f"Pose {{ translation {x} {y} 0 rotation 0 0 1 {self.yaw} children [ {' '.join(solids)} ] }}")
        self.actor_rotation.setSFRotation([0., 0., 1., self.yaw])
        self.actor.setSFVec3f(self.local(2.65, self.sign * .28))

    def update(self, mode, time):
        if mode != self.mode:
            self.mode, self.started = mode, time
        if mode.startswith("blind_walk"):
            elapsed = time - self.started
            forward = 2.65 + min(elapsed, 1.) * .50
            side = self.sign * (.28 + min(max(elapsed - 1., 0.) * .46, 1.42))
            self.actor.setSFVec3f(self.local(forward, side))

    def tag_xy(self):
        x, y, _ = self.actor.getSFVec3f()
        return x - .134 * cos(self.yaw), y - .134 * sin(self.yaw)

    def record(self, stamp, tag_xy, rates):
        x, y, _ = self.body.getPosition()
        x, y = x-self.origin[0], y-self.origin[1]
        c, s = cos(self.yaw), sin(self.yaw)
        matrix = self.body.getOrientation()
        yaw = atan2(matrix[3], matrix[0]) - self.yaw
        body = model_geometry()[1]
        gap = min(panel_gap(c*x+s*y, c*y-s*x, yaw, body["length_m"], body["width_m"], panel)
                  for panel in self.panels)
        if gap <= 0:
            self.robot.simulationQuit(1)
            raise AssertionError("Closed cabinet footprint reached a corner panel")
        if gap < self.minimum_gap:
            self.minimum_gap = gap
            print("CORNER minimum separating gap", round(gap, 5), flush=True)
        with self.evidence.open("a", encoding="ascii") as out:
            out.write(" ".join(map(str, (stamp, *tag_xy, *rates))) + "\n")
