"""Measure how a servo really follows tiny command steps (dead zone / backlash).

Run on the Pi with the tracker stopped (needs camera + servos):
    cd ~/laser-tracker && python3 tools/deadzone.py [--axis tilt|pan|both] [--hz 100]

Steps the servo one PCA9685 tick at a time: up 30, down 60, up 30. After
each step the picture is compared with the previous one (phase
correlation, small shifts match well even on the plain white board) and
the shifts are added up, so we see how far the camera really moved. Prints, per
direction, how far the real position trails the command (lag) and how big
the jumps are when it finally moves. Laser stays off. Servos are released.
Raw data: /tmp/dz_<axis>.csv
"""
import argparse
import os
import statistics as st
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker import detect as D  # noqa: E402
from tracker.camera import Camera  # noqa: E402
from tracker.control import DEFAULTS  # noqa: E402
from tracker.servo import PCA9685  # noqa: E402

CENTER = {"pan": 1500.0, "tilt": 1375.0}
CH = {"pan": 0, "tilt": 1}


def gray(cam):
    for _ in range(2):
        cam.read()
    return np.float32(cv2.cvtColor(cam.read(), cv2.COLOR_BGR2GRAY))


def run_axis(cam, servo, axis, settle):
    ch = CH[axis]
    other = 1 - ch
    servo.set_us(other, CENTER["tilt" if axis == "pan" else "pan"])
    c0 = CENTER[axis]
    step = servo.step_us
    # approach from below so the start is on the "moving up" side
    servo.set_us(ch, c0 - 60)
    time.sleep(0.6)
    servo.set_us(ch, c0)
    time.sleep(0.8)
    prev = gray(cam)
    ref = prev
    win = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    # px per µs and sign: tilt + moves content down (+y), pan + moves content left (-x)
    k = DEFAULTS["ky"] if axis == "tilt" else -DEFAULTS["kx"]
    plan = [1] * 30 + [-1] * 60 + [1] * 30
    cmd = 0.0
    real = 0.0
    rows = []
    for d in plan:
        cmd += d * step
        servo.set_us(ch, c0 + cmd)
        time.sleep(settle)
        g = gray(cam)
        (dx, dy), conf = cv2.phaseCorrelate(prev, g, win)
        prev = g
        real += (dy if axis == "tilt" else dx) / k
        rows.append((d, cmd, real, conf))
    with open(f"/tmp/dz_{axis}.csv", "w") as f:
        f.write("dir,cmd,real,conf\n")
        for r in rows:
            f.write(",".join(f"{v:.3f}" for v in r) + "\n")

    # lag = how far the real position trails the command, in the steady part of each leg
    def lag(seg, sign):
        return st.median([sign * (c - r) for _, c, r, _ in seg])
    up1, down, up2 = rows[10:30], rows[45:90], rows[105:120]
    lag_up = st.median([lag(up1, 1), lag(up2, 1)])
    lag_down = lag(down, -1)
    reals = [r for _, _, r, _ in rows]
    jumps = [abs(b - a) for a, b in zip(reals, reals[1:]) if abs(b - a) > 0.8]
    frozen = sum(1 for a, b in zip(reals, reals[1:]) if abs(b - a) <= 0.8)
    conf = st.median([r[3] for r in rows])
    print(f"[{axis}] step {step:.2f}us | real trails command: going up {lag_up:5.1f}us, going down {lag_down:5.1f}us"
          f" | moves in jumps of ~{st.median(jumps) if jumps else 0:4.1f}us, no-move steps {frozen}/{len(rows) - 1}"
          f" | match confidence {conf:.2f}")
    servo.set_us(ch, c0)
    return lag_up, lag_down


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["tilt", "pan", "both"], default="both")
    ap.add_argument("--hz", type=float, default=100)
    ap.add_argument("--settle", type=float, default=0.25)
    args = ap.parse_args()
    cam = Camera()
    cfg = D.load_config()
    if cfg["camera"]:
        cam.lock(cfg["camera"])
    servo = PCA9685(freq=args.hz)
    try:
        for axis in (["tilt", "pan"] if args.axis == "both" else [args.axis]):
            run_axis(cam, servo, axis, args.settle)
    finally:
        servo.release(0)
        servo.release(1)
        servo.close()
        cam.close()


if __name__ == "__main__":
    main()
