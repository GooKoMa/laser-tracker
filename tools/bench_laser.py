"""Test 1: how close does the laser dot land to the ball centre?

Put the ball somewhere in the arena and leave it still. Then on the Pi:
    cd ~/laser-tracker && python3 tools/bench_laser.py [--secs 30] [--learn] [--ball-mm 40]

Runs the tracker with the laser on. While the ball is held still, the laser
is blinked off about once a second; the off/on picture difference shows the
dot on the ball (tracker/probe.py). Prints a score table.
--learn also corrects the aim point from the measurements (saved to
config/laser.json when the tracker stops).

The camera can only be used by one program: stop other trackers first
(MB102 switch runner included, but keep the servo power on).
"""
import argparse
import csv
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker.probe import summary  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=30)
    ap.add_argument("--every", type=float, default=0.7, help="seconds between measurements")
    ap.add_argument("--learn", action="store_true", help="correct the aim from the measurements")
    ap.add_argument("--ball-mm", type=float, help="real ball diameter, to show errors in mm")
    ap.add_argument("--log", default="/tmp/probe.csv")
    args = ap.parse_args()

    busy = subprocess.run(["pgrep", "-fa", "^python3 -m tracker.track"], capture_output=True, text=True).stdout
    if busy.strip():
        print("다른 추적 프로그램이 카메라를 쓰고 있어요. 먼저 끄세요:\n" + busy)
        sys.exit(1)

    cmd = ["python3", "-m", "tracker.track", "--port", "0", "--probe", str(args.every), "--probe-log", args.log]
    if args.learn:
        cmd.append("--aim-learn")
    print(f"{args.secs:.0f}초 측정 ({'자동 보정 켬' if args.learn else '보정 없이'}) ...", flush=True)
    with open("/tmp/bench_track.log", "w") as out:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
        try:
            time.sleep(args.secs)
        finally:
            p.send_signal(signal.SIGTERM)
            p.wait(timeout=10)

    with open(args.log) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    s = summary(rows, args.ball_mm)
    if not s:
        print("측정값이 없어요. 공이 화면에 있고 가만히 있는지, 서보 전원이 켜져 있는지 확인하세요.")
        sys.exit(2)
    mm = s.get("mm_per_px")

    def L(px):
        return f"{px:5.1f}px" + (f" ({px * mm:4.1f}mm)" if mm else "")
    print(f"측정 {s['n']}번 | 공 반지름 {s['r']:.1f}px")
    print(f"  평균 치우침      x {s['mean_dx']:+5.1f}px  y {s['mean_dy']:+5.1f}px   (+x 오른쪽, +y 아래)")
    print(f"  중심과의 거리    평균 {L(s['mean_dist'])}  중앙값 {L(s['median_dist'])}  90% {L(s['p90_dist'])}  최대 {L(s['max_dist'])}")
    print(f"  흩어짐(표준편차) {L(s['spread'])}")
    print(f"  공 위에 맞음     {100 * s['on_ball']:5.1f}%   중심 근처(반지름 30% 안) {100 * s['centre']:5.1f}%")
    print("  각 측정 (dx,dy): " + " ".join(f"({r['dx']:+.1f},{r['dy']:+.1f})" for r in rows))


if __name__ == "__main__":
    main()
