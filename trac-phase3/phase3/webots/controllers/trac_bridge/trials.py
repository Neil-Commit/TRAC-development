"""Opt-in rendered trials, only in a dedicated Webots process."""
from pathlib import Path


def capture(robot, camera, actor, step, camera_node):
    folder = Path(__file__).resolve().parents[3] / "docs" / "captures"
    folder.mkdir(exist_ok=True)
    mount = camera_node.getField("translation")
    forward, _, initial_height = mount.getSFVec3f()
    for height in (1., initial_height, 1.25):
        mount.setSFVec3f([forward, 0., height])
        for distance in (.7, 1., 1.3, 2.):
            actor.setSFVec3f([forward + .134 + distance, 0., 0.])
            for _ in range(5):
                if robot.step(step) == -1:
                    return
            path = folder / f"h{height:g}_d{distance:.1f}.png"
            if camera.saveImage(str(path), 100) != 0:
                raise RuntimeError("Unable to save rendered capture")
            path.with_suffix(".bgra").write_bytes(camera.getImage())
    robot.simulationQuit(0)


def capture_rgb_evaluation(robot, camera, step, destination, mount):
    """Render shared evaluation inputs. Camera workers never read scenario fields."""
    from math import pi

    directory = Path(destination)
    forward, _, initial_height = mount.getField("translation").getSFVec3f()
    directory.mkdir(parents=True, exist_ok=True)
    mechanic = robot.getFromDef("MECHANIC")
    actor = mechanic.getField("translation")
    rotation = mechanic.getField("rotation")
    tag = robot.getFromDef("MECHANIC_TAG").getField("translation")
    visible = tag.getSFVec3f()

    def save(name):
        for _ in range(3):
            if robot.step(step) == -1:
                raise RuntimeError("Webots ended during evaluation capture")
        if camera.saveImage(str(directory / f"{name}.png"), 100) != 0:
            raise RuntimeError(f"Could not save evaluation frame {name}")

    if (directory / "mounts").is_dir():
        for height in (1., 1.05, 1.10, 1.15, 1.17, 1.20, 1.25):
            mount.getField("translation").setSFVec3f([forward, 0., height])
            for distance in (.8, 1., 1.3, 2., 3.):
                for side in (0, -1, 1):
                    actor.setSFVec3f([forward + .134 + distance, side * .32, 0.])
                    save(f"mounts/h{height:.2f}_d{distance:.1f}_s{side}")
        robot.simulationQuit(0)
        return

    if (directory / "pose").is_dir():
        from math import radians

        def place(height, pitch):
            for node in (mount, robot.getFromDef("CAMERA_BOARD")):
                if node:
                    node.getField("translation").setSFVec3f([forward, 0., height])
                    node.getField("rotation").setSFRotation([0., 1., 0., -radians(pitch)])

        for height, pitch in ((1., 0), (initial_height, 0), (1.1, 0), (1.2, 0), (1., 5), (1., 10), (initial_height, 5)):
            place(height, pitch)
            for distance in (.7, .8, .9, 1., 1.1, 1.2, 1.3, 1.5, 2., 3.):
                for side in (0, -1, 1):
                    actor.setSFVec3f([forward + .134 + distance, side * .32, 0.])
                    save(f"pose/h{height:g}_p{pitch}_d{distance:.1f}_s{side}")
        place(initial_height, 0)
    if (directory / "turns").is_dir():
        from math import cos, radians, sin

        for side in (-1, 1):
            for distance in (1., 1.3, 2.):
                for i in range(33):
                    shift = side * max(0, 8 - abs(i - 8)) * distance * .095
                    angle = radians(side * max(0, 8 - abs(i - 24)) * 11.25)
                    actor.setSFVec3f([forward + distance + .134*cos(angle), shift + .134*sin(angle), 0.])
                    rotation.setSFRotation([0., 0., 1., angle])
                    save(f"turns/s{side}_d{distance:.1f}_{i:02d}")
        rotation.setSFRotation([0., 0., 1., 0.])
    for distance in (.7, 1., 1.3, 2., 3.):
        actor.setSFVec3f([forward + .134 + distance, 0., 0.])
        save(f"range_{distance:.1f}")
    if (directory / "tag_matrix").is_dir():
        from math import cos, radians, sin, tan

        badge = robot.getFromDef("MECHANIC_TAG")
        shape = badge.getField("children").getMFNode(0)
        geometry = shape.getField("geometry").getSFNode()
        points = geometry.getField("coord").getSFNode().getField("point")
        children = mechanic.getField("children")
        backing = children.getMFNode(children.getCount() - 2).getField("children").getMFNode(0)
        size = backing.getField("geometry").getSFNode().getField("size")
        for mm in ((100.2,) if (directory / "standard_badge").exists() else (100.2, 120., 150.)):
            half = mm / 2000
            size.setSFVec3f([.006, 2 * half + .045, 2 * half + .045])
            for i, (y, z) in enumerate(((1, -1), (-1, -1), (-1, 1), (1, 1))):
                points.setMFVec3f(i, [0., y * half, z * half])
            for distance in (.7, 1., 1.3, 2., 3., 4., 5.):
                for angle in range(-75, 76, 15):
                    yaw = radians(angle)
                    actor.setSFVec3f([forward + distance + .134 * cos(yaw), .134 * sin(yaw), 0.])
                    rotation.setSFRotation([0., 0., 1., yaw])
                    save(f"tag_matrix/m{mm:g}_d{distance:.1f}_a{angle}")
            rotation.setSFRotation([0., 0., 1., 0.])
            for i in range(-18, 19):
                actor.setSFVec3f([forward + .134 + 2., i / 20 * 2 * tan(camera.getFov() / 2), 0.])
                save(f"tag_matrix/m{mm:g}_edge_{i+18:02}")
        if not (directory / "standard_badge").exists():
            robot.simulationQuit(0)
            return
    for index in range(32):
        if index < 22:
            actor.setSFVec3f([2.65 + .014 * index, .015 * index, 0.])
            rotation.setSFRotation([0., 0., 1., .018 * index])
        elif index < 27:
            actor.setSFVec3f([-1., 0., 0.])
        else:
            actor.setSFVec3f([2.75, 0., 0.])
            rotation.setSFRotation([0., 0., 1., 0. if index == 31 else pi])
        tag.setSFVec3f([0., 0., 1.22] if 10 <= index < 17 else visible)
        save(f"route_{index:03d}")
    robot.simulationQuit(0)
