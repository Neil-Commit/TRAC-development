"""Render tag ID 0 and supply scripted torso landmarks to the real Phase 0.1 pipeline."""
from dataclasses import replace

import cv2
import numpy as np

from trac.calibration import CameraCalibration
from trac.config import AppConfig
from trac.human_pose import Landmark, PersonPose, PoseResult, PoseStats
from trac.pipeline import TracPipeline
from trac.pose import tag_object_points


class ScriptedPose:
    def submit(self, frame, frame_id, frame_time):
        self.result = PoseResult(self.people, frame_id, frame_time, (1280, 720), 20.0)
        return True

    def latest(self):
        return self.result

    def stats(self):
        return PoseStats()

    def close(self):
        pass


def person_at(x):
    points = {side + "_" + joint: Landmark(x + sign * width, y, 1.0)
              for side, sign in (("left", -1), ("right", 1))
              for joint, width, y in (("shoulder", 70, 260), ("hip", 56, 460))}
    return PersonPose(points)


def replacement_frames(*, loss_only=False):
    config = AppConfig()
    config = replace(config, human_pose=replace(config.human_pose, enabled=True))
    matrix = np.array([[800., 0., 640.], [0., 800., 360.], [0., 0., 1.]])
    calibration = CameraCalibration(matrix, np.zeros((1, 5)), 1280, 720, 0.3)
    source = ScriptedPose()
    pipeline = TracPipeline(config, calibration, pose_source=source)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, 160)
    corners = np.float32([[0, 0], [160, 0], [160, 160], [0, 160]])
    yaw = np.deg2rad(15)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, 0., -s], [0., -1., 0.], [-s, 0., -c]])

    def scene(x):
        pts, _ = cv2.projectPoints(tag_object_points(0.1), rotation, np.array([x, 0., 2.]),
                                   matrix, calibration.dist_coeffs)
        transform = cv2.getPerspectiveTransform(corners, pts.reshape(4, 2).astype(np.float32))
        image = cv2.warpPerspective(marker, transform, (1280, 720), borderValue=255)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if loss_only:
        try:
            source.people = (person_at(780),)
            image = scene(.35)
            for i in range(1,7):
                pipeline.process(image, i / 30)
            return pipeline.process(np.full_like(image, 255), 7 / 30)
        finally:
            pipeline.close()

    # Six verified frames, three hidden frames, then the tag reappears on the second torso.
    first, second = scene(0.), scene(0.7)
    old = person_at(640)
    try:
        source.people = (old,)
        for i, image in enumerate([first] * 6 + [np.full_like(first, 255)] * 3, 1):
            pipeline.process(image, i / 30)
        source.people = (old, person_at(920))
        return [pipeline.process(second, i / 30) for i in range(10, 15)]
    finally:
        pipeline.close()
