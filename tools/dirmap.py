"""Measure how the picture moves when each servo moves (px per µs).

Run on the Pi with nothing else using the camera:
    cd ~/laser-tracker && python3 tools/dirmap.py [--crop]

Centres both servos, takes a picture, moves pan by +STEP µs, then tilt by
+STEP µs, and compares pictures with phase correlation. Prints kx, ky for
tracker/control.py DEFAULTS. The servos are released at the end.
Pictures are saved as /tmp/dm_*.jpg.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker import detect as D  # noqa: E402
from tracker.camera import Camera  # noqa: E402
from tracker.servo import PCA9685  # noqa: E402

STEP = 110
CENTER = 1500


def grab(cam, name):
    time.sleep(0.6)
    for _ in range(3):
        cam.read()
    f = cam.read()
    cv2.imwrite(f"/tmp/dm_{name}.jpg", f)
    return np.float32(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", action="store_true", help="old centre-crop camera mode")
    args = ap.parse_args()

    cam = Camera(full_fov=not args.crop)
    cfg = D.load_config()
    if cfg["camera"]:
        cam.lock(cfg["camera"])
    servo = PCA9685()
    try:
        servo.set_us(0, CENTER)
        servo.set_us(1, CENTER)
        g0 = grab(cam, "center")
        servo.set_us(0, CENTER + STEP)
        g1 = grab(cam, "pan_plus")
        servo.set_us(0, CENTER)
        time.sleep(0.5)
        servo.set_us(1, CENTER + STEP)
        g2 = grab(cam, "tilt_plus")
        servo.set_us(1, CENTER)
        time.sleep(0.5)
    finally:
        servo.release(0)
        servo.release(1)
        servo.close()
        cam.close()

    h, w = g0.shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (px, py), rp = cv2.phaseCorrelate(g0, g1, win)
    (tx, ty), rt = cv2.phaseCorrelate(g0, g2, win)
    print(f"pan  +{STEP}us: picture moved dx={px:+.1f}px dy={py:+.1f}px (confidence {rp:.2f})")
    print(f"tilt +{STEP}us: picture moved dx={tx:+.1f}px dy={ty:+.1f}px (confidence {rt:.2f})")
    # camera turns right when pan grows -> content moves left (dx < 0); kx is the size
    print(f"kx = {abs(px) / STEP:.3f} px/us   ky = {abs(ty) / STEP:.3f} px/us")


if __name__ == "__main__":
    main()
