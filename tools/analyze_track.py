"""How well did the laser stay on a MOVING ball? Reads a tracker log.

    python3 -m tracker.track --log /tmp/run.csv      (move the ball, Ctrl+C)
    python3 tools/analyze_track.py /tmp/run.csv [--ball-px 11]

The camera rides with the laser, so the ball's pixel distance from the aim
point (where the laser lands) IS the pointing error at that moment. Printed
per speed band: hit % (error < ball radius), mean error, and its split:
lag (+ = laser behind the ball) and inward (+ = laser outside the curve).
Runs on the Mac too (no OpenCV needed).
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker import motion_err as M  # noqa: E402
from tracker.control import DEFAULTS  # noqa: E402


def load(path, kx, ky):
    rows, states = [], {}
    with open(path) as f:
        for r in csv.DictReader(f):
            states[r["state"]] = states.get(r["state"], 0) + 1
            if r["state"] != "TRACK" or not r["bx"] or not r.get("aim_x") or not r["vel_pan"]:
                continue
            ex = (float(r["bx"]) - float(r["aim_x"])) / kx
            ey = -(float(r["by"]) - float(r["aim_y"])) / ky
            rows.append((float(r["t"]), ex, ey, float(r["vel_pan"]), float(r["vel_tilt"])))
    return rows, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--ball-px", type=float, default=11.0, help="ball radius in pixels")
    args = ap.parse_args()
    kx, ky = DEFAULTS["kx"], DEFAULTS["ky"]
    rows, states = load(args.log, kx, ky)
    total = sum(states.values())
    print(f"frames {total}: " + ", ".join(f"{k} {v} ({100 * v / total:.0f}%)" for k, v in states.items()))
    if not rows:
        print("TRACK frames with a ball: none")
        return
    radius = args.ball_px / ((kx + ky) / 2)
    frames = M.split(rows)
    M.print_table(M.table(frames, radius), radius)
    allhit = sum(f["err"] < radius for f in frames) / len(frames)
    print(f"  all TRACK frames: hit {100 * allhit:.0f}%")


if __name__ == "__main__":
    main()
