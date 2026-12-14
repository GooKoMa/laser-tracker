"""Pi camera wrapper: 320x240 BGR frames with exposure / white balance locked.

HSV thresholds only stay valid if the camera stops adjusting colour and
brightness on its own, so after a short auto period we freeze the values.
"""
import time

from picamera2 import Picamera2

SIZE = (320, 240)


class Camera:
    def __init__(self, size=SIZE, fps=30):
        self.size = size
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": size, "format": "RGB888"},  # RGB888 = BGR byte order for OpenCV
            controls={"FrameRate": fps},
            buffer_count=4,
        )
        self.cam.configure(cfg)
        self.cam.start()
        self.locked = None

    def read(self):
        return self.cam.capture_array("main")

    def auto_then_lock(self, settle=2.0):
        """Let auto exposure / AWB settle, then freeze the values it chose."""
        self.cam.set_controls({"AeEnable": True, "AwbEnable": True})
        t_end = time.time() + settle
        while time.time() < t_end:
            self.read()
        m = self.cam.capture_metadata()
        vals = {
            "ExposureTime": int(m["ExposureTime"]),
            "AnalogueGain": float(m["AnalogueGain"]),
            "ColourGains": [float(g) for g in m["ColourGains"]],
        }
        self.lock(vals)
        return vals

    def lock(self, vals):
        self.cam.set_controls({
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(vals["ExposureTime"]),
            "AnalogueGain": float(vals["AnalogueGain"]),
            "ColourGains": tuple(vals["ColourGains"]),
        })
        self.locked = dict(vals)
        # let the new settings reach the frames
        for _ in range(4):
            self.read()

    def close(self):
        self.cam.stop()
        self.cam.close()
