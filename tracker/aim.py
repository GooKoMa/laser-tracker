"""Aim point: the pixel where the laser dot shows up in the picture.

The laser sits beside the camera, so its dot is not at the picture centre.
The tracker puts the ball on this pixel instead of the centre.

aim(pan, tilt) = base + manual + learned(pan, tilt)
- base:    measured once with tools/laser_calib.py (laser off/on picture difference)
- manual:  nudged by hand from the live page (applies everywhere)
- learned: small corrections on a coarse pan/tilt grid, learned while tracking
           when the dot is seen next to the ball (distance to the floor differs
           across the arena, so the right aim point differs a little too)
Saved in config/laser.json.
"""
import json
import math
import os

import cv2
import numpy as np

PATH = os.path.join(os.path.dirname(__file__), "..", "config", "laser.json")
PAN_NODES = [1000.0, 1250.0, 1500.0, 1750.0, 2000.0]
TILT_NODES = [1100.0, 1375.0, 1650.0]


# --- finding the dot --------------------------------------------------------
def find_dot_diff(off_frames, on_frames, min_peak=40):
    """Laser dot from pictures with the laser off and on (same camera pose).
    Returns (x, y, peak) or None."""
    off = np.mean([f.astype(np.float32) for f in off_frames], axis=0)
    on = np.mean([f.astype(np.float32) for f in on_frames], axis=0)
    # mean over B,G,R: the dot's core turns white (all channels rise), while the
    # red glow the beam leaves on nearby wood raises mostly R -> dot wins
    score = np.clip(on - off, 0, None).mean(axis=2)
    score = cv2.GaussianBlur(score, (3, 3), 0)
    peak = float(score.max())
    if peak < min_peak:
        return None
    mask = (score > 0.5 * peak).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    py, px = np.unravel_index(int(np.argmax(score)), score.shape)
    best = lab[py, px]  # the spot holding the brightest pixel
    ys, xs = np.nonzero(lab == best)
    w = score[ys, xs]
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), peak


def laser_mask(hsv):
    """Pixels that look like the red laser dot (red and bright, or a
    near-white core with a red tint)."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h <= 8) | (h >= 165)) & (s >= 80) & (v >= 140)
    core = (v >= 235) & ((h <= 10) | (h >= 160)) & (s >= 25)
    return (red | core).astype(np.uint8)


def find_dot_live(bgr, ball, near, radius=45, min_area=2, max_area=120):
    """Laser dot near `near` (expected pixel) while the laser is on, ignoring
    the ball itself. Returns (x, y) or None. None also when it is unclear
    (dot on the ball, hidden, or several red spots)."""
    h, w = bgr.shape[:2]
    x0, x1 = int(max(0, near[0] - radius)), int(min(w, near[0] + radius + 1))
    y0, y1 = int(max(0, near[1] - radius)), int(min(h, near[1] + radius + 1))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = laser_mask(hsv)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m[np.hypot(xx - ball["x"], yy - ball["y"]) <= ball["r"] * 1.3] = 0  # not on the ball
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    spots = [(cent[i][0] + x0, cent[i][1] + y0) for i in range(1, n)
             if min_area <= stats[i, cv2.CC_STAT_AREA] <= max_area]
    if len(spots) != 1:
        return None
    return spots[0]


# --- aim map ---------------------------------------------------------------
def _weights(pan, tilt):
    """Bilinear weights of the grid nodes around (pan, tilt)."""
    def axis(nodes, v):
        v = min(max(v, nodes[0]), nodes[-1])
        for i in range(len(nodes) - 1):
            if v <= nodes[i + 1]:
                t = (v - nodes[i]) / (nodes[i + 1] - nodes[i])
                return [(i, 1 - t), (i + 1, t)]
        return [(len(nodes) - 1, 1.0)]
    return [((i, j), wi * wj) for i, wi in axis(PAN_NODES, pan) for j, wj in axis(TILT_NODES, tilt)
            if wi * wj > 0]


class Aimer:
    def __init__(self, base=None, manual=(0.0, 0.0), learned=None, gain=0.5, limit=60.0):
        self.base = list(base) if base else None   # None = not calibrated
        self.manual = list(manual)
        self.learned = learned or [[[0.0, 0.0] for _ in TILT_NODES] for _ in PAN_NODES]
        self.gain, self.limit = gain, limit
        self.changed = False
        self.n_learn = 0

    @classmethod
    def load(cls, path=PATH):
        if not os.path.exists(path):
            return cls()
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            # e.g. emptied by a power cut while saving: aim at the picture centre
            print(f"{path} 를 읽을 수 없음 → 조준점 보정 없이 시작")
            return cls()
        return cls(d.get("base"), d.get("manual", (0.0, 0.0)), d.get("learned"))

    def save(self, path=PATH):
        # write a temp file, flush it to the SD card, then swap it in: a power cut
        # at any moment leaves either the old or the new file, never an empty one
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"base": self.base, "manual": self.manual, "learned": self.learned,
                       "pan_nodes": PAN_NODES, "tilt_nodes": TILT_NODES}, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self.changed = False

    @property
    def calibrated(self):
        return self.base is not None

    def aim_at(self, pan, tilt, centre=(160.0, 120.0)):
        bx, by = self.base if self.base else centre
        lx = ly = 0.0
        for (i, j), w in _weights(pan, tilt):
            lx += w * self.learned[i][j][0]
            ly += w * self.learned[i][j][1]
        return bx + self.manual[0] + lx, by + self.manual[1] + ly

    def learn(self, pan, tilt, err):
        """err = dot pixel - ball pixel: the dot landed that far from the ball,
        so the aim point should move that way (a part of it each time)."""
        for (i, j), w in _weights(pan, tilt):
            for k in range(2):
                v = self.learned[i][j][k] + self.gain * w * err[k]
                self.learned[i][j][k] = max(-self.limit, min(self.limit, v))
        self.changed = True
        self.n_learn += 1

    def nudge(self, dx, dy):
        self.manual[0] += dx
        self.manual[1] += dy
        self.changed = True

    def reset_learned(self):
        self.learned = [[[0.0, 0.0] for _ in TILT_NODES] for _ in PAN_NODES]
        self.changed = True


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
