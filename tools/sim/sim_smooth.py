"""Moving ball with a realistic servo (dead zone + PCA9685 steps) and pixel
noise: is the servo motion smooth (few direction reversals / stalls) and how
far behind is it? Use to tune Kalman / PID / hold settings."""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tracker.control import Tracker, LEGACY  # noqa: E402

STEP = 10000 / 4096   # PCA9685 at 100 Hz
# measured with tools/deadzone.py: real position trails the command by this much
# (up, down) and moves in ~5 µs jumps
LAG = [(5.0, 5.0), (5.0, 13.0)]
GRAIN = 5.2


def servo_model(act, want, lag, dt):
    up, down = lag
    if want - act > up:
        target = want - up
    elif act - want > down:
        target = want + down
    else:
        return act
    target = act + round((target - act) / GRAIN) * GRAIN   # moves in whole jumps
    return act + dt / (0.07 + dt) * (target - act) if abs(target - act) >= GRAIN else act


def run(path, cfg=None, T=8.0, dead=None, noise=0.6, seed=2):
    random.seed(seed)
    trk = Tracker({**LEGACY, **(cfg or {})})
    dt = 1 / 30
    x0, y0 = path(0)
    act = [x0, y0]
    trk.pan, trk.tilt = x0, y0
    trk.seen = [x0, y0]
    trk.cmd_hist.clear()
    trk.cmd_hist.extend([(x0, y0)] * 2)
    hist = [(x0, y0)] * 3
    t = 0.0
    cmds, errs = [[], []], []
    while t < T:
        bx, by = path(t)
        for i in range(2):
            want = round(hist[-3][i] / STEP) * STEP
            act[i] = servo_model(act[i], want, LAG[i], dt)
        px = 160 + (bx - act[0]) * trk.c["kx"] + random.gauss(0, noise)
        py = 120 - (by - act[1]) * trk.c["ky"] + random.gauss(0, noise)
        p, ti, _ = trk.step([{"x": px, "y": py, "r": 10, "area": 300, "fill": 0.9, "contrast": 1.0}], dt)
        hist.append(tuple(trk.servo_out()))
        if t > 1.0:
            cmds[0].append(act[0])   # judge the REAL servo motion
            cmds[1].append(act[1])
            errs.append(math.hypot(bx - act[0], by - act[1]))
        t += dt
    rev = stall = 0
    for c in cmds:
        d = [b - a for a, b in zip(c, c[1:])]
        mv = [x for x in d if abs(x) > 0.3]
        rev += sum(1 for a, b in zip(mv, mv[1:]) if a * b < 0)
        stall += sum(1 for x in d if abs(x) <= 0.3)
    secs = len(cmds[0]) / 30
    rms = math.sqrt(sum(e * e for e in errs) / len(errs))
    return rev / secs, stall / (2 * len(cmds[0])), rms


def tri(t, lo, hi, v):
    """back and forth between lo and hi at speed v"""
    span = hi - lo
    k = (v * t) % (2 * span)
    return lo + (k if k < span else 2 * span - k)


PATHS = {
    "slow 40us/s": lambda t: (tri(t, 1300, 1700, 40), tri(t, 1300, 1500, 20)),
    "medium 120us/s": lambda t: (tri(t, 1200, 1800, 120), tri(t, 1250, 1500, 50)),
    "fast 300us/s": lambda t: (tri(t, 1150, 1850, 300), tri(t, 1200, 1550, 90)),
    "circle r100 0.3Hz": lambda t: (1500 + 100 * math.cos(1.88 * t), 1375 + 100 * math.sin(1.88 * t)),
    "still": lambda t: (1400.0, 1400.0),
}


def table(name, cfg=None):
    print(f"--- {name}")
    for k, f in PATHS.items():
        r, s, e = run(f, cfg)
        print(f"   {k:20s} reversals/s {r:5.1f}  frozen {100*s:4.0f}%  error rms {e:6.1f}us")


if __name__ == "__main__":
    table("backlash compensation OFF", {"comp": False})
    table("backlash compensation ON")
