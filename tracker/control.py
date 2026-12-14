"""Tracking logic without hardware: detections in, servo pulses + laser state out.

Coordinates
-----------
Everything is expressed in servo-pulse units (µs). A ball seen at pixel (bx, by)
while the servos sit at (pan, tilt) is at "world" direction

    wx = pan  + (bx - CX) / KX        (ball right of centre -> larger pan)
    wy = tilt - (by - CY) / KY        (ball above centre   -> larger tilt)

KX, KY were measured with tools/dirmap.py (pan +110µs moved the picture 126px).
Working in these units means the Kalman filter sees the ball's own motion, not
the camera's.

The servos do not jump to a new command: they lag (servo_tau) and the frame we
get was exposed a little earlier (cam_delay_frames). (pan, tilt) above must be
where the camera really pointed when the frame was taken, so a small model of
that lag runs alongside. Using the commanded value instead makes a still ball
look like it is moving, and the loop runs away.

States
------
LOST  : no ball. Laser off, servos hold (wide scan comes in step 6).
TRACK : ball detected this frame. Laser on.
COAST : ball hidden for a moment. Keep following the Kalman prediction,
        laser on, for at most coast_s, then LOST.
"""
import math
from collections import deque

from .kalman import Kalman1D

DEFAULTS = {
    "cx": 160.0, "cy": 120.0,
    "kx": 1.15, "ky": 0.95,          # px per µs (measured)
    "pan_center": 1500, "tilt_center": 1500,
    "pan_min": 1000, "pan_max": 2000,
    "tilt_min": 1100, "tilt_max": 1650,  # tilt up = larger; cap keeps the laser low
    "kp": 10.0, "ki": 1.0, "kd": 0.15,   # PID on angle error (1/s, 1/s², -)
    "ff": 1.0,                       # feed-forward of the ball's Kalman speed
    "max_rate": 2500.0,              # µs/s servo slew limit
    "deadband": 2.0,                 # µs; ignore smaller errors (stops jitter)
    "lead_s": 0.06,                  # aim this far ahead (camera + servo delay)
    "coast_s": 0.4,                  # how long to trust the prediction alone
    "acquire_frames": 2,             # consecutive sightings before locking on
    "track_min_fill": 0.35,          # looser roundness near the prediction (motion blur)
    "acquire_min_fill": 0.55,        # roundness needed to start tracking (= HSV min_fill)
    "accel_std": 1500.0, "meas_std": 3.0,  # accel: ball may turn sharply (sim-tuned)
    "i_limit": 40.0,                 # anti-windup (µs·s)
    "servo_tau": 0.05,               # s; servo first-order response time
    "cam_delay_frames": 1,           # frames between a command and the frame that shows it
}


class PID:
    def __init__(self, kp, ki, kd, i_limit):
        self.kp, self.ki, self.kd, self.i_limit = kp, ki, kd, i_limit
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev = None

    def step(self, e, dt):
        self.i = max(-self.i_limit, min(self.i_limit, self.i + e * dt))
        d = 0.0 if self.prev is None or dt <= 0 else (e - self.prev) / dt
        self.prev = e
        return self.kp * e + self.ki * self.i + self.kd * d


class Tracker:
    def __init__(self, cfg=None):
        self.c = dict(DEFAULTS)
        if cfg:
            self.c.update(cfg)
        c = self.c
        self.pan = float(c["pan_center"])
        self.tilt = float(c["tilt_center"])
        # modelled pose of the camera when the current frame was exposed
        self.seen = [self.pan, self.tilt]
        self.cmd_hist = deque([(self.pan, self.tilt)] * (int(c["cam_delay_frames"]) + 1),
                              maxlen=int(c["cam_delay_frames"]) + 1)
        self.kf = [Kalman1D(c["accel_std"], c["meas_std"]) for _ in range(2)]
        self.pid = [PID(c["kp"], c["ki"], c["kd"], c["i_limit"]) for _ in range(2)]
        self.state = "LOST"
        self.missed_s = 0.0
        self.acq = []  # recent sightings while LOST
        self.last = None  # last chosen blob (pixels), for drawing

    # --- coordinate helpers -------------------------------------------------
    def to_world(self, bx, by):
        c = self.c
        return self.seen[0] + (bx - c["cx"]) / c["kx"], self.seen[1] - (by - c["cy"]) / c["ky"]

    def to_pixel(self, wx, wy):
        c = self.c
        return c["cx"] + (wx - self.seen[0]) * c["kx"], c["cy"] - (wy - self.seen[1]) * c["ky"]

    def predicted_pixel(self):
        if not self.kf[0].ready:
            return None
        return self.to_pixel(self.kf[0].pos, self.kf[1].pos)

    # --- main step ----------------------------------------------------------
    def step(self, blobs, dt):
        """blobs: candidate list from detect.candidates (pixels, best first).
        Returns (pan_us, tilt_us, laser_on)."""
        c = self.c
        # where was the camera pointing for this frame?
        a = dt / (c["servo_tau"] + dt)
        old = self.cmd_hist[0]
        for i in range(2):
            self.seen[i] += a * (old[i] - self.seen[i])
        for kf in self.kf:
            kf.predict(dt)

        chosen = self._choose(blobs)
        self.last = chosen
        if chosen is not None:
            wx, wy = self.to_world(chosen["x"], chosen["y"])
            if self.state == "LOST":
                for kf, z in zip(self.kf, (wx, wy)):
                    kf.reset(z)
                for p in self.pid:
                    p.reset()
            else:
                self.kf[0].update(wx)
                self.kf[1].update(wy)
            self.state = "TRACK"
            self.missed_s = 0.0
        elif self.state in ("TRACK", "COAST"):
            self.missed_s += dt
            self.state = "COAST" if self.missed_s <= c["coast_s"] else "LOST"
            if self.state == "LOST":
                self.acq.clear()

        if self.state in ("TRACK", "COAST"):
            self._drive(dt)
        self.cmd_hist.append((self.pan, self.tilt))
        return self.pan, self.tilt, self.state in ("TRACK", "COAST")

    def _choose(self, blobs):
        c = self.c
        if self.state == "LOST":
            # need the same ball in a few consecutive frames before locking on
            strict = [b for b in blobs if b["fill"] >= c["acquire_min_fill"]]
            if not strict:
                self.acq.clear()
                return None
            b = strict[0]
            w = self.to_world(b["x"], b["y"])
            if self.acq and math.dist(w, self.acq[-1]) > 40:
                self.acq.clear()
            self.acq.append(w)
            if len(self.acq) >= c["acquire_frames"]:
                self.acq.clear()
                return b
            return None
        # tracking: nearest believable blob to the prediction
        px, py = self.kf[0].pos, self.kf[1].pos
        gate = max(25.0, self.kf[0].gate(), self.kf[1].gate())
        best, best_d = None, gate
        for b in blobs:
            if b["fill"] < c["track_min_fill"]:
                continue
            d = math.dist(self.to_world(b["x"], b["y"]), (px, py))
            if d < best_d:
                best, best_d = b, d
        return best

    def _drive(self, dt):
        c = self.c
        out = []
        for axis, (kf, pid) in enumerate(zip(self.kf, self.pid)):
            target = kf.ahead(c["lead_s"])
            cur = self.pan if axis == 0 else self.tilt
            e = target - cur
            if abs(e) < c["deadband"]:
                e = 0.0
            rate = pid.step(e, dt) + c["ff"] * kf.vel
            rate = max(-c["max_rate"], min(c["max_rate"], rate))
            out.append(cur + rate * dt)
        self.pan = max(c["pan_min"], min(c["pan_max"], out[0]))
        self.tilt = max(c["tilt_min"], min(c["tilt_max"], out[1]))

