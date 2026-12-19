"""Opt-in rendered trials, only in a dedicated Webots process."""
from pathlib import Path


def capture(robot, camera, actor, step):
    folder = Path(__file__).resolve().parents[3] / "docs" / "captures"
    folder.mkdir(exist_ok=True)
    mount = robot.getFromDef("MOUNT").getField("translation")
    for height in (.8, 1., 1.2):
        mount.setSFVec3f([.28, 0., height])
        for distance in (.7, 1., 1.3, 2.):
            actor.setSFVec3f([.28 + .134 + distance, 0., 0.])
            for _ in range(5):
                if robot.step(step) == -1:
                    return
            path = folder / f"h{height:.1f}_d{distance:.1f}.png"
            if camera.saveImage(str(path), 100) != 0:
                raise RuntimeError("Unable to save rendered capture")
            path.with_suffix(".bgra").write_bytes(camera.getImage())
    robot.simulationQuit(0)
