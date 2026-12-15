"""Still ball with a realistic servo: PCA9685 4.88 µs steps + servo dead zone.
Shows whether the aim sits still or hunts back and forth."""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tracker.control import Tracker, LEGACY  # noqa: E402

STEP = 20000 / 4096  # PCA9685 resolution in µs


def run(name, dead, T=8.0, ball=(1262.0, 1351.0), cfg=None, move=None):
    random.seed(1)
    trk = Tracker({**LEGACY, **(cfg or {})})
    dt = 1 / 30
    act = [1500.0, 1500.0]   # where the servo really points
    hist = [(1500.0, 1500.0)] * 3
    t = 0.0
    cmds = [[], []]
    errs = []
    while t < T:
        bx, by = move(t) if move else ball
        for i in range(2):
            want = round(hist[-3][i] / STEP) * STEP          # what the PCA9685 can output
            if abs(want - act[i]) > dead:                    # servo only reacts past its dead zone
                target = want - math.copysign(dead, want - act[i]) * 0.5
                a = dt / (0.07 + dt)
                act[i] += a * (target - act[i])
        px = 160 + (bx - act[0]) * trk.c["kx"] + random.gauss(0, 0.05)
        py = 120 - (by - act[1]) * trk.c["ky"] + random.gauss(0, 0.05)
        p, ti, _ = trk.step([{"x": px, "y": py, "r": 10, "area": 300, "fill": 0.92, "contrast": 1.0}], dt)
        hist.append((p, ti))
        if t > 3.0:
            cmds[0].append(p)
            cmds[1].append(ti)
            errs.append(math.hypot(bx - act[0], by - act[1]))
        t += dt
    rng = [max(c) - min(c) for c in cmds]
    flips = sum(1 for c in cmds for a, b, d in zip(c, c[1:], c[2:]) if (b - a) * (d - b) < 0 and abs(d - b) > 0.5)
    print(f"{name:34s} cmd range pan {rng[0]:5.1f} tilt {rng[1]:5.1f} µs | "
          f"aim error mean {sum(errs)/len(errs):5.1f} max {max(errs):5.1f} µs | direction flips {flips}")


if __name__ == "__main__":
    for dead in (0.0, 4.0, 8.0):
        run(f"still ball, servo dead zone {dead:.0f}us", dead)
    run("slow drift 30us/s, dead zone 8us", 8.0, move=lambda t: (1262 + 30 * t, 1351.0))
