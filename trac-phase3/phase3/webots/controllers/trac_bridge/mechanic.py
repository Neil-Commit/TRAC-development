"""Keyboard controls affect the mannequin only. The supervisor owns the robot."""
from math import pi


def move(position, yaw, keys, dt):
    speed = .55
    x, y, z = position
    dx = int(ord("W") in keys) - int(ord("S") in keys)
    dy = int(ord("A") in keys) - int(ord("D") in keys)
    scale = speed * dt / (2**.5 if dx and dy else 1.)
    x = max(-4.0, min(4.0, x + dx*scale))
    y = max(-3.0, min(3.0, y + dy*scale))
    yaw += (int(ord("Q") in keys)-int(ord("E") in keys)) * .8 * dt
    return [x, y, z], (yaw + pi) % (2*pi) - pi


class Mechanic:
    def __init__(self, robot, node, step):
        self.keyboard = robot.getKeyboard()
        self.keyboard.enable(step)
        self.position = node.getField("translation")
        self.rotation = node.getField("rotation")
        self.yaw = 0.
        print("Mechanic controls: click the Webots 3D view, WASD move, Q/E turn.", flush=True)

    def update(self, dt, keys=None):
        if keys is None:
            keys = self.pressed_keys()
        position, self.yaw = move(self.position.getSFVec3f(), self.yaw, keys, dt)
        self.position.setSFVec3f(position)
        self.rotation.setSFRotation([0., 0., 1., self.yaw])

    def pressed_keys(self):
        keys = set()
        while True:
            key = self.keyboard.getKey()
            if key < 0:
                break
            keys.add(key & 0xffff)
        return keys
