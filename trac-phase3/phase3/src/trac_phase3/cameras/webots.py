from math import radians, tan
from queue import Empty
from time import monotonic
from .base import Frame
from ..geometry import bgra_to_bgr


# Width, height, horizontal FOV in radians, target delivery rate.
CAMERAS = {
    "webots-default": (1280, 720, 1.4, 10),
    "imx708-standard": (1920, 1080, radians(66), 15),
    "imx708-wide-480p": (640, 480, radians(102), 15),
    "imx708-wide-540p": (960, 540, radians(102), 15),
    "imx708-wide-720p": (1280, 720, radians(102), 15),
    "imx708-wide-864p": (1536, 864, radians(102), 15),
    "imx708-wide-1080p": (1920, 1080, radians(102), 15),
    "imx708-wide-3mp": (2304, 1296, radians(102), 10),
    "imx708-wide-native": (4608, 2592, radians(102), 2),
}


def configure_camera(cfg, name):
    if cfg["input"] != "webots" or name not in CAMERAS:
        raise ValueError("Expected a Webots camera preset")
    w, h, fov, fps = CAMERAS[name]
    cfg.update(camera_profile=name, camera_width=w, camera_height=h,
               camera_fov_rad=fov, camera_fps=fps)


def decode_image(raw, width, height):
    if len(raw) == width * height * 4:
        return bgra_to_bgr(raw, width, height)
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != (height, width, 3):
        raise ValueError("Invalid Webots image dimensions")
    return img


def encode_image(raw, width, height):
    import cv2
    img = bgra_to_bgr(raw, width, height)
    ok, encoded = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Camera encoding failed")
    return encoded.tobytes()


def calibration(cfg, factory):
    import numpy as np
    w, h = cfg["camera_width"], cfg["camera_height"]
    f = w / (2 * tan(cfg["camera_fov_rad"] / 2))
    k = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1.]])
    return factory(k, np.zeros((1, 5)), w, h, 0.)


class WebotsCamera:
    def __init__(self, frames):
        self.frames, self.seq = frames, 0

    def open(self):
        pass

    def read_latest(self, timeout_s):
        try:
            stamp, w, h, raw, *localization = self.frames.get(timeout=timeout_s)
        except Empty:
            return None
        received = None
        if len(localization) == 4:
            pose, session, self.seq, received = localization
            localization = (pose, session)
        else:
            self.seq += 1
        start = monotonic()
        image = decode_image(raw, w, h)
        return Frame(image, self.seq, stamp, "webots", *localization, received=received,
                     decode_ms=(monotonic()-start)*1000)

    def close(self):
        pass
