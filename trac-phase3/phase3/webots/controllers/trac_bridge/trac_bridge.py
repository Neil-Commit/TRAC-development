"""Webots controller: camera frames to supervisor and supervisor-only wheel commands."""
import json
import os
import math
from dataclasses import replace
from pathlib import Path
from queue import Queue, Empty, Full
import socket
import sys
from threading import Thread, Event
from time import monotonic

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from trac_phase3.wire import REPLY, ZERO, receive, decode_reply, pack_frame
from trac_phase3.contracts import DrawerFeedback, HOLD
from trac_phase3.motion_trace import motion_trace
from drawers import Drawers
from mechanic import Mechanic
from control_link import ControlLink
from trac_phase3.geometry import ramp_wheels, validate_geometry


class Link:
    """One request in flight at a time. Only the stepping thread touches Webots devices."""

    def __init__(self, address, travel=.27):
        self.travel = travel
        self.connected = False
        self.address = address
        self.frames, self.done = Queue(1), Event()
        self.output = (0., ZERO, HOLD)

    def command(self, now):
        expiry, rates, drawer = self.output
        return (rates, drawer) if now < expiry else (ZERO, HOLD)

    def speeds(self, now):
        return self.command(now)[0]

    def send(self, frame):
        try:
            self.frames.put_nowait(frame)
        except Full:
            try:
                self.frames.get_nowait()
            except Empty:
                pass
            self.frames.put_nowait(frame)

    def run(self):
        while not self.done.is_set():
            try:
                with socket.create_connection(self.address, timeout=.25) as conn:
                    self.connected = True
                    last_decision = last_action = 0
                    active = HOLD
                    while not self.done.is_set():
                        try:
                            seq, stamp, w, h, fov, image, *extra = self.frames.get(timeout=.1)
                        except Empty:
                            continue
                        if not 0 <= monotonic() - stamp < .25:
                            self.output = (0., ZERO, HOLD)
                            continue
                        conn.settimeout(.20)
                        feedback = extra[0] if extra else DrawerFeedback(stamp, supported=False)
                        magic = b"CAM3" if len(extra) > 1 and extra[1] == "png" else b"CAM2"
                        conn.sendall(pack_frame(seq, stamp, w, h, fov, len(image), feedback, magic) + image)
                        packet = receive(conn, REPLY.size, stamp + .30)
                        expiry, rates, drawer, decision = decode_reply(packet, seq, monotonic(), self.travel)
                        if decision and decision < last_decision:
                            raise ValueError("Old supervisor decision")
                        if drawer != HOLD:
                            if active == drawer and monotonic() >= self.output[0]:
                                raise TimeoutError("Drawer authorization expired")
                            if (not feedback.supported or drawer.action_id < last_action
                                    or (drawer.action_id == last_action and drawer != active)):
                                raise ValueError("Old or unsupported drawer action")
                            last_action = drawer.action_id
                        last_decision = max(decision, last_decision)
                        active = drawer
                        self.output = expiry, rates, drawer
            except Exception as exc:
                self.output = (0., ZERO, HOLD)
                self.connected = False
                print("Webots stopped", exc, flush=True)
                self.done.wait(.5)


def main() -> None:
    from controller import Supervisor
    robot = Supervisor()
    step = int(robot.getBasicTimeStep())
    motors = [robot.getDevice(side + " wheel motor") for side in ("left", "right")]
    for motor in motors:
        motor.setPosition(float("inf"))
        motor.setVelocity(0.)
    motion_trace("motor setup", names=[motor.getName() for motor in motors], mode="velocity")
    cfg = json.loads((ROOT / "config/supervisor.json").read_text(encoding="utf-8"))
    validate_geometry(cfg)
    body = cfg["cabinet_geometry"]
    forward = body["camera_forward_m"]
    height = body["camera_height_m"]
    increment = body["wheel_acceleration_rad_s2"] * step / 1000
    applied = ZERO
    if cfg["host"] != "127.0.0.1":
        raise ValueError("Local supervisor required")
    drawers = Drawers(robot, cfg["compartments"])
    if os.environ.get("TRAC_DRIVE_TRIAL") == "1":
        cfg["port"] = int(os.environ.get("TRAC_TRIAL_PORT", cfg["port"]))
        if not 1 <= cfg["port"] <= 65534:
            raise ValueError("Invalid test port")
    link = ControlLink((cfg["host"], cfg["port"]), cfg["compartments"]["travel_m"])
    try:
        from trac_phase3.cameras.webots import configure_camera
        configure_camera(cfg, os.environ.get("TRAC_CAMERA_PROFILE", "webots-default"))
        if cfg["camera_profile"] == "imx708-wide-native" and "TRAC_RGB_EVAL_DIR" not in os.environ:
            raise ValueError("Native resolution is for offline Webots captures only")
        mount = robot.getFromDef("MOUNT")
        if drawers.supported:
            for node in (mount, robot.getFromDef("CAMERA_BOARD")):
                xyz = node.getField("translation").getSFVec3f()
                if math.dist(xyz, (forward, 0., height)) > 1e-6:
                    raise ValueError("Cabinet camera mount differs from supervisor geometry")
            if any(motor.getMaxVelocity() != cfg["wheel_geometry"]["max_wheel_rps"] for motor in motors):
                raise ValueError("Cabinet motor speed limit differs from supervisor geometry")
        camera = robot.getDevice("camera")
        if cfg["camera_profile"] != "webots-default":
            # R2025a keeps the original render buffer when editing width/height.
            from controller import Camera
            old = robot.getFromDef("TRAC_MOCK")
            if old:
                old.remove()
                robot.step(step)
            robot.getSelf().getField("children").importMFNodeFromString(-1,
                f'DEF TRAC_MOCK Camera {{ translation {forward} 0 {height} name "imx708" '
                f'width {cfg["camera_width"]} height {cfg["camera_height"]} '
                f'fieldOfView {cfg["camera_fov_rad"]} near 0.05 far 10 }}')
            if robot.step(step) == -1:
                return
            mount = robot.getFromDef("TRAC_MOCK")
            camera = Camera("imx708")
        evaluating = "TRAC_RGB_EVAL_DIR" in os.environ or os.environ.get("TRAC_RENDER_TRIAL") == "1"
        period = 1 if evaluating else max(1, round(1000 / (cfg["camera_fps"] * step)))
        camera.enable(step * period)
        print("TRAC camera", cfg["camera_profile"], camera.getWidth(), camera.getHeight(), camera.getFov(), flush=True)
        if ((camera.getWidth(), camera.getHeight()) != (cfg["camera_width"], cfg["camera_height"])
                or not math.isclose(camera.getFov(), cfg["camera_fov_rad"], abs_tol=1e-5)):
            raise ValueError("Webots camera preset mismatch")
        actor = robot.getFromDef("MECHANIC").getField("translation")
        if "TRAC_RGB_EVAL_DIR" in os.environ:
            from trials import capture_rgb_evaluation
            capture_rgb_evaluation(robot, camera, step, os.environ["TRAC_RGB_EVAL_DIR"], mount)
            return
        if os.environ.get("TRAC_RENDER_TRIAL") == "1":
            from trials import capture
            capture(robot, camera, actor, step, mount)
            return
        Thread(target=link.run, daemon=True).start()
        seq = 0
        trial = os.environ.get("TRAC_DRIVE_TRIAL") == "1"
        cabinet_trial = os.environ.get("TRAC_CABINET_TRIAL") == "1"
        if cabinet_trial:
            from cabinet_checks import CabinetChecks
            checks = CabinetChecks(robot)
        trial_input = os.environ.get("TRAC_MECHANIC_TRIAL_FILE") if trial else None
        mechanic = (Mechanic(robot, robot.getFromDef("MECHANIC"), step)
                    if trial_input or not (trial or cabinet_trial) else None)
        if trial_input:
            trial_input = Path(trial_input)
            tag_position = robot.getFromDef("MECHANIC_TAG").getField("translation")
            visible_tag = tag_position.getSFVec3f()
            old_marker = None
            keys, camera_mode, marker = "-", "wait", "visible"
            recovery_scene = None
        camera_tick = 0
        transitions = []
        if trial:
            height = float(os.environ.get("TRAC_TRIAL_HEIGHT", height))
            mount.getField("translation").setSFVec3f([forward, 0., height])
            board = robot.getFromDef("CAMERA_BOARD")
            if board:
                board.getField("translation").setSFVec3f([forward, 0., height])
        started = monotonic()
        last_moving = None
        last_applied_motion = None
        blind_corner = None
        while robot.step(step) != -1:
            t = robot.getTime()
            camera_ready = True
            corner_truth = blind_corner.tag_xy() if blind_corner else None
            if trial_input:
                scene = trial_input.read_text(encoding="ascii").split()
                if len(scene) >= 3:
                    keys, camera_mode, marker = scene[:3]
                camera_ready = camera_mode == "live"
                show_tag = marker == "visible"
                if show_tag != old_marker:
                    tag_position.setSFVec3f(visible_tag if show_tag else [0., 0., 1.22])
                    old_marker = show_tag
                    motion_trace("rendered tag", visible=show_tag)
                if len(scene) == 4:
                    if recovery_scene is None:
                        from recovery_trial_scene import BlindCornerScene, RecoveryTrialScene
                        if scene[3].startswith("blind_ready_"):
                            blind_corner = BlindCornerScene(robot, scene[3].split("_")[-1],
                                                            trial_input.with_suffix(".truth"))
                            recovery_scene = blind_corner
                        else:
                            recovery_scene = RecoveryTrialScene(robot)
                    recovery_scene.update(scene[3], t)
                else:
                    mechanic.update(step / 1000, {ord(key) for key in keys})
            elif trial and os.environ.get("TRAC_CONTROL_SOAK") == "1":
                actor.setSFVec3f([2.35+.30*math.sin(t*.5),.10*math.sin(t*.5),0.])
            elif mechanic is None:
                actor.setSFVec3f([2.55, 0., 0.])
            else:
                mechanic.update(step / 1000)
            stamp = monotonic()
            feedback = drawers.measure(stamp)
            orientation = drawers.body.getOrientation()
            localized = replace(feedback, yaw_rad=math.atan2(orientation[3], orientation[0]),
                                position_xy=tuple(drawers.body.getPosition()[:2]),
                                bridge_session=link.session)
            link.feedback = localized
            camera_tick += 1
            capture = camera_ready and camera_tick % period == 0
            if capture:
                image = camera.getImage()
                if image is None:
                    raise RuntimeError("Camera unavailable")
                seq += 1
                w, h = camera.getWidth(), camera.getHeight()
                link.send((seq, stamp, w, h, camera.getFov(), bytes(image), localized, "bgra"))
            rates, command = link.command(monotonic())
            if not drawers.step(feedback, command, step / 1000):
                rates = ZERO
            applied = rates = ramp_wheels(applied, rates, increment)
            for motor, rate in zip(motors, rates):
                motor.setVelocity(rate)
            if capture and corner_truth is not None:
                blind_corner.record(stamp, corner_truth, rates)
            moving = rates != ZERO
            if moving != last_applied_motion:
                motion_trace("motor application", left=motors[0].getVelocity(), right=motors[1].getVelocity(),
                             x=robot.getSelf().getPosition()[0], feedback_fault=feedback.fault)
                last_applied_motion = moving
            if cabinet_trial:
                checks.observe(feedback, rates, command, link)
            if trial and not trial_input:
                rates = tuple(m.getVelocity() for m in motors)
                moving = rates != ZERO
                if moving != last_moving:
                    transitions.append(moving)
                    print("TRIAL Webots wheel targets", rates, "x", robot.getSelf().getPosition()[0], flush=True)
                    last_moving = moving
                if monotonic() - started > 14 and os.environ.get("TRAC_CONTROL_SOAK") != "1":
                    required = 3 if os.environ.get("TRAC_APPROACH_TRIAL") == "1" else 5
                    passed = len(transitions) >= required and not transitions[0] and not moving
                    print("TRIAL wheel sequence", transitions, "passed", passed, flush=True)
                    robot.simulationQuit(0 if passed else 1)
                    return
    finally:
        link.done.set()
        for motor in motors:
            try:
                motor.setVelocity(0.)
            except Exception as exc:
                print("Motor stop failed", exc)


if __name__ == "__main__":
    main()
