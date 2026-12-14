"""Measure where the laser dot appears in the picture (aim point).

Run on the Pi with the tracker stopped (it needs the camera):
    cd ~/laser-tracker && python3 tools/laser_calib.py            # one point (centre of the arena)
    python3 tools/laser_calib.py --pan 1500 --tilt 1300           # one point, chosen pose
    python3 tools/laser_calib.py --grid                           # every grid node (fills the learned map)

Points the servos, takes pictures with the laser off and on, and finds the dot
from the difference. The dot must land on something visible (floor, board).
Saves config/laser.json. Laser turns off and servos are released at the end.
Pictures: /tmp/lc_on.jpg, /tmp/lc_diff.jpg
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker import aim as A  # noqa: E402
from tracker import detect as D  # noqa: E402
from tracker import laser  # noqa: E402
from tracker.camera import Camera  # noqa: E402
from tracker.servo import PCA9685  # noqa: E402


def frames(cam, n):
    for _ in range(2):
        cam.read()  # drop frames exposed before the change
    return [cam.read() for _ in range(n)]


def measure(cam, servo, pan, tilt, save=False):
    servo.set_us(0, pan)
    servo.set_us(1, tilt)
    time.sleep(0.8)
    laser.off()
    time.sleep(0.15)
    off = frames(cam, 4)
    laser.on()
    time.sleep(0.15)
    on = frames(cam, 4)
    laser.off()
    dot = A.find_dot_diff(off, on)
    if save:
        cv2.imwrite("/tmp/lc_on.jpg", on[-1])
        d = cv2.absdiff(on[-1], off[-1])
        cv2.imwrite("/tmp/lc_diff.jpg", cv2.convertScaleAbs(d, alpha=3))
    return dot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pan", type=float, default=1500)
    ap.add_argument("--tilt", type=float, default=1375)
    ap.add_argument("--grid", action="store_true", help="also measure every grid node")
    args = ap.parse_args()

    cam = Camera()
    cfg = D.load_config()
    if cfg["camera"]:
        cam.lock(cfg["camera"])
    servo = PCA9685()
    aimer = A.Aimer.load()
    try:
        dot = measure(cam, servo, args.pan, args.tilt, save=True)
        if dot is None:
            print("레이저 점을 못 찾았어요 (/tmp/lc_on.jpg 확인). 점이 바닥에 보이는지 확인하세요.")
            return
        again = measure(cam, servo, args.pan, args.tilt)
        print(f"레이저 점: ({dot[0]:.1f}, {dot[1]:.1f})px  밝기차 {dot[2]:.0f}"
              + (f"  | 다시 재기: ({again[0]:.1f}, {again[1]:.1f})" if again else ""))
        aimer.base = [round(dot[0], 2), round(dot[1], 2)]
        aimer.manual = [0.0, 0.0]
        aimer.reset_learned()
        if args.grid:
            for i, p in enumerate(A.PAN_NODES):
                for j, t in enumerate(A.TILT_NODES):
                    d = measure(cam, servo, p, t)
                    if d is None:
                        print(f"  pan {p:.0f} tilt {t:.0f}: 못 찾음 (0으로 둠)")
                        continue
                    aimer.learned[i][j] = [round(d[0] - dot[0], 2), round(d[1] - dot[1], 2)]
                    print(f"  pan {p:.0f} tilt {t:.0f}: ({d[0]:.1f}, {d[1]:.1f}) → 보정 "
                          f"({aimer.learned[i][j][0]:+.1f}, {aimer.learned[i][j][1]:+.1f})")
        aimer.save()
        print(f"저장: {os.path.normpath(A.PATH)}")
    finally:
        laser.off()
        servo.release(0)
        servo.release(1)
        servo.close()
        cam.close()


if __name__ == "__main__":
    main()
