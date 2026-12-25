"""OpenCV DNN adapter for the OpenCV Zoo MediaPipe person detector."""
from dataclasses import dataclass

import cv2
import numpy as np


SIZE = 224
SCORE_THRESHOLD = .35
ANCHORS = SIZE * np.array([((x + .5) / grid, (y + .5) / grid)
                           for grid, repeats in ((28, 2), (14, 2), (7, 6))
                           for y in range(grid) for x in range(grid) for _ in range(repeats)],
                          dtype=np.float32)


@dataclass(frozen=True)
class PersonRegion:
    center: tuple[float, float]
    radius: float
    score: float


class PersonDetector:
    def __init__(self, model):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.outputs = self.net.getUnconnectedOutLayersNames()

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = SIZE / max(height, width)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (SIZE - w) // 2, (SIZE - h) // 2
        resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        image = cv2.copyMakeBorder(resized, top, SIZE - h - top, left, SIZE - w - left,
                                   cv2.BORDER_CONSTANT)
        blob = cv2.dnn.blobFromImage(image, 1 / 127.5, (SIZE, SIZE), (127.5,) * 3, swapRB=True)
        self.net.setInput(blob)
        return self.decode(self.net.forward(self.outputs), (left, top), (w / width, h / height))

    @staticmethod
    def decode(tensors, padding, scale):
        if sorted(t.shape for t in tensors) != [(1, len(ANCHORS), 1), (1, len(ANCHORS), 12)]:
            raise ValueError("Unexpected person detector output. Use the documented OpenCV Zoo ONNX model.")
        logits, offsets = sorted(tensors, key=lambda t: t.shape[-1])
        scores = 1 / (1 + np.exp(-np.clip(logits[0, :, 0], -80., 80.)))
        rows = offsets[0]
        keep = (scores >= SCORE_THRESHOLD) & np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > 0).all(axis=1)
        rows, scores, anchors = rows[keep], scores[keep], ANCHORS[keep]
        if not len(rows):
            return ()
        wh = rows[:, 2:4]
        boxes = np.column_stack((rows[:, :2] + anchors - wh * .5, wh))
        indices = np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), SCORE_THRESHOLD, .35)).ravel()
        regions = []
        for index in indices:
            points = (rows[index, 8:12].reshape(2, 2) + anchors[index] - padding) / scale
            radius = float(np.linalg.norm(points[0] - points[1]))
            if radius >= 4:
                regions.append(PersonRegion(tuple(map(float, points[0])), radius, float(scores[index])))
        return tuple(regions)
