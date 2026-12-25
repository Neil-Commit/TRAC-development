from time import monotonic
from .base import Frame, LatestCamera


class Webcam(LatestCamera):
    def __init__(self, settings, factory):
        super().__init__()
        self.settings, self.factory = settings, factory
        self.device = None

    def start_device(self):
        c = self.settings.camera
        self.device = self.factory(c.index, c.width, c.height, c.disable_autofocus)

    def capture(self, seq):
        # VideoCapture supplies no verified exposure time. Include blocking read time.
        stamp = monotonic()
        image = self.device.read()
        if image is None:
            raise RuntimeError("Webcam frame unavailable")
        return Frame(image, seq, stamp, str(self.settings.calibration.path))

    def stop_device(self):
        if self.device is not None:
            self.device.release()
