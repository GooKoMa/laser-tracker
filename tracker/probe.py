"""Measure where the laser dot really lands relative to the ball.

While the ball is held still with the laser on, the laser is switched off for
a moment: one picture with the laser off, one with it on again. Their
difference shows the dot even when it sits on the orange ball (where colour
alone cannot find it). Result: dot - ball centre in pixels.

The main loop asks `laser_override()` each frame (None = leave the laser to
the tracker) and feeds every frame to `step()`.
"""
import math

import numpy as np

from . import aim as A

SETTLE_FRAMES = 2   # frames to skip after switching (the switch may land mid-exposure)


class Prober:
    def __init__(self, every_s=1.0, min_peak=15):
        self.every_s = every_s
        self.min_peak = min_peak
        self.phase = "idle"      # idle -> off -> on -> idle
        self.n = 0
        self.last_t = 0.0
        self.off_frame = None
        self.off_ball = None
        self.pose = None
        self.results = []        # every measurement (dicts)
        self.misses = 0          # measurements where no dot was found

    def laser_override(self):
        return {"idle": None, "off": False, "on": True}[self.phase]

    def abort(self):
        self.phase = "idle"
        self.off_frame = None

    def step(self, frame, now, calm, laser_ok, ball, pose):
        """calm: ball tracked and held still. laser_ok: laser on long enough (only
        needed to start). ball: tracked blob of this frame. pose: servo command.
        Returns a result dict when a measurement finishes."""
        if self.phase == "idle":
            if calm and laser_ok and ball and now - self.last_t >= self.every_s:
                self.phase, self.n, self.pose = "off", 0, pose
            return None
        # a measurement is running: everything must stay put
        if not (calm and ball) or pose != self.pose:
            self.abort()
            return None
        self.n += 1
        if self.n < SETTLE_FRAMES:
            return None
        if self.phase == "off":
            self.off_frame, self.off_ball = frame.copy(), dict(ball)
            self.phase, self.n = "on", 0
            return None
        # phase "on": compare
        self.phase = "idle"
        self.last_t = now
        b0, b1 = self.off_ball, ball
        if math.hypot(b0["x"] - b1["x"], b0["y"] - b1["y"]) > 1.5:
            return None  # ball moved between the two pictures
        bx, by = (b0["x"] + b1["x"]) / 2, (b0["y"] + b1["y"]) / 2
        r = (b0["r"] + b1["r"]) / 2
        R = int(max(12, 3 * r))  # look around the ball only (not the wood glow far away)
        h, w = frame.shape[:2]
        x0, x1 = max(0, int(bx) - R), min(w, int(bx) + R + 1)
        y0, y1 = max(0, int(by) - R), min(h, int(by) + R + 1)
        dot = A.find_dot_diff([self.off_frame[y0:y1, x0:x1]], [frame[y0:y1, x0:x1]], self.min_peak)
        self.off_frame = None
        if dot is None:
            self.misses += 1
            return None
        dx, dy = dot[0] + x0 - bx, dot[1] + y0 - by
        res = {"t": round(now, 3), "pan": round(self.pose[0], 1), "tilt": round(self.pose[1], 1),
               "bx": round(bx, 2), "by": round(by, 2), "r": round(r, 2),
               "dx": round(dx, 2), "dy": round(dy, 2), "dist": round(math.hypot(dx, dy), 2),
               "peak": round(dot[2], 1)}
        self.results.append(res)
        return res


def summary(results, ball_mm=None):
    """Score table numbers from a list of results."""
    if not results:
        return None
    d = np.array([[x["dx"], x["dy"]] for x in results])
    dist = np.hypot(d[:, 0], d[:, 1])
    r = np.array([x["r"] for x in results])
    s = {
        "n": len(results),
        "mean_dx": float(d[:, 0].mean()), "mean_dy": float(d[:, 1].mean()),
        "mean_dist": float(dist.mean()), "median_dist": float(np.median(dist)),
        "p90_dist": float(np.percentile(dist, 90)), "max_dist": float(dist.max()),
        "spread": float(np.hypot(*d.std(axis=0))),
        "r": float(r.mean()),
        "on_ball": float((dist < r).mean()),          # dot inside the ball outline
        "centre": float((dist < 0.3 * r).mean()),     # within 30% of the radius from the centre
    }
    if ball_mm:
        s["mm_per_px"] = ball_mm / (2 * s["r"])
    return s
