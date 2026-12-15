"""Ball going round in circles at different speeds, realistic servo (same model
as sim_smooth.py). Does the laser stay on the ball? Is it behind (lag) or
outside the curve (inward)?
    python3 tools/sim/sim_circle.py
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tracker.control import Tracker, LEGACY  # noqa: E402
from tracker import motion_err as M  # noqa: E402
from sim_smooth import STEP, LAG, servo_model  # noqa: E402

BALL_R_PX = 11


def run(cfg=None, R=200, hz=0.6, T=8.0, noise=0.6, seed=3, delay_frames=2):
    random.seed(seed)
    w = 2 * math.pi * hz
    path = lambda t: (1500 + R * math.cos(w * t), 1375 + R * math.sin(w * t))  # noqa: E731
    trk = Tracker({**LEGACY, **(cfg or {})})
    dt = 1 / 30
    x0, y0 = path(0)
    act = [x0, y0]
    trk.pan, trk.tilt = x0, y0
    trk.seen = [x0, y0]
    hist = [(x0, y0)] * (delay_frames + 1)
    rows = []
    t = 0.0
    while t < T:
        bx, by = path(t)
        for i in range(2):
            want = round(hist[-1 - delay_frames][i] / STEP) * STEP
            act[i] = servo_model(act[i], want, LAG[i], dt)
        ax, ay = trk.c.get("aim_x") or trk.c["cx"], trk.c.get("aim_y") or trk.c["cy"]
        px = ax + (bx - act[0]) * trk.c["kx"] + random.gauss(0, noise)
        py = ay - (by - act[1]) * trk.c["ky"] + random.gauss(0, noise)
        trk.step([{"x": px, "y": py, "r": BALL_R_PX, "area": 300, "fill": 0.9, "contrast": 1.0}], dt)
        hist.append(tuple(trk.servo_out()))
        if t > 2.0:
            rows.append((t, bx - act[0], by - act[1], -R * w * math.sin(w * t), R * w * math.cos(w * t)))
        t += dt
    return M.split(rows)


def summary(frames, radius):
    hit = sum(f["err"] < radius for f in frames) / len(frames)
    lag = sum(f["lag"] for f in frames) / len(frames)
    inw = [f["inward"] for f in frames if f["inward"] is not None]
    return hit, sum(f["err"] for f in frames) / len(frames), lag, sum(inw) / len(inw)


CASES = [(150, 0.5), (200, 0.6), (200, 0.9), (250, 1.0), (300, 1.2)]


def compare(variants, delay_frames=2):
    radius = BALL_R_PX / Tracker().c["kx"]
    print(f"servo command delay {delay_frames} frames; ball radius {radius:.0f}us; hit% / |err| / lag / inward (us)")
    head = "".join(f"  r{R} {hz}Hz ({2 * math.pi * hz * R:.0f}us/s)".ljust(30) for R, hz in CASES)
    print(f"{'':24s}{head}")
    for name, cfg in variants:
        cells = []
        for R, hz in CASES:
            h, e, lag, inw = summary(run(cfg, R, hz, delay_frames=delay_frames), radius)
            cells.append(f"  {100 * h:3.0f}% {e:5.1f} {lag:+5.1f} {inw:+5.1f}".ljust(30))
        print(f"{name:24s}{''.join(cells)}")


if __name__ == "__main__":
    compare([("now", None)])
