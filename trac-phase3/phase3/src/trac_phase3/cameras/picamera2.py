import time
from .base import Frame, LatestCamera


def capture_time(sensor_ns, exposure_us, boot_ns, now):
    if type(sensor_ns) is not int or not 0 < sensor_ns <= boot_ns:
        raise ValueError("Invalid Pi sensor timestamp")
    if type(exposure_us) is not int or exposure_us < 0:
        raise ValueError("Invalid exposure duration")
    return now - (boot_ns - sensor_ns + exposure_us * 1000) / 1e9


class PiCamera(LatestCamera):
    def __init__(self, cfg):
        super().__init__()
        self.size = cfg["camera_width"], cfg["camera_height"]
        self.focus = cfg["lens_position"]
        self.fps = cfg["camera_fps"]
        self.calibration = str(cfg["pi_calibration"])
        self.device = None
        self.last_sensor = 0

    def start_device(self):
        from picamera2 import Picamera2
        from libcamera import controls
        self.device = Picamera2()
        # Picamera2 RGB888 arrays use OpenCV B,G,R byte order.
        config = self.device.create_video_configuration(
            main={"size": self.size, "format": "RGB888"}, controls={"FrameRate": self.fps,
                "AfMode": controls.AfModeEnum.Manual, "LensPosition": self.focus},
            buffer_count=4, queue=False)
        self.device.configure(config)
        self.device.start()

    def capture(self, seq):
        req = self.device.capture_request()
        try:
            meta = req.get_metadata()
            sensor = meta["SensorTimestamp"]
            stamp = capture_time(sensor, meta["ExposureTime"],
                                 time.clock_gettime_ns(time.CLOCK_BOOTTIME), time.monotonic())
            if sensor <= self.last_sensor:
                raise RuntimeError("Repeated Pi camera frame")
            self.last_sensor = sensor
            image = req.make_array("main")
            if image.shape != (self.size[1], self.size[0], 3) or image.dtype.name != "uint8":
                raise RuntimeError("Unexpected camera format")
            return Frame(image.copy(), seq, stamp, self.calibration, received=time.monotonic())
        finally:
            req.release()

    def stop_device(self):
        if self.device is not None:
            self.device.close()
