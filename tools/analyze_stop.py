"""Sudden-stop behaviour from a tracker log recorded with --inject stopgo.

    python3 -m tracker.track --no-laser --port 0 --inject stopgo --log /tmp/s.csv
    python3 tools/analyze_stop.py /tmp/s.csv

For every stop of the virtual ball: speed before the stop, how far the aim
overshot past the ball (peak), how many times it swung from one side to the
other (swings), and how long until it stays on the ball (settle).
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker.control import DEFAULTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--ball-px", type=float, default=11.0)
    args = ap.parse_args()
    kx, ky = DEFAULTS["kx"], DEFAULTS["ky"]
    radius = args.ball_px / ((kx + ky) / 2)
    rows = list(csv.DictReader(open(args.log)))
    stops = []
    for i in range(1, len(rows)):
        a, b = rows[i - 1], rows[i]
        va = (float(a["inj_vpan"]), float(a["inj_vtilt"]))
        vb = (float(b["inj_vpan"]), float(b["inj_vtilt"]))
        if (abs(va[0]) + abs(va[1]) > 1) and (abs(vb[0]) + abs(vb[1]) < 1):
            axis = 0 if abs(va[0]) > abs(va[1]) else 1
            stops.append((i, axis, va[axis]))
    print(f"ball radius {radius:.0f}us")
    print(f"  {'axis':4s} {'speed':>6s} {'peak':>6s} {'swings':>6s} {'settle':>7s}  {'rest: pan range/flips':>22s} {'tilt range/flips':>17s}  states")
    totals = {"cmd_pan": 0, "cmd_tilt": 0}
    for i, axis, v in stops:
        t0 = float(rows[i]["t"])
        seg = [r for r in rows[i:] if float(r["t"]) - t0 < 1.5]
        errs, states = [], set()
        for r in seg:
            states.add(r["state"])
            if not r["bx"]:
                errs.append(None)
                continue
            ex = (float(r["bx"]) - float(r["aim_x"])) / kx
            ey = -(float(r["by"]) - float(r["aim_y"])) / ky
            errs.append((float(r["t"]) - t0, ex if axis == 0 else ey, (ex * ex + ey * ey) ** 0.5))
        good = [e for e in errs if e]
        # + = laser past the ball in the old direction of travel (overshoot)
        sgn = 1 if v > 0 else -1
        peak = max((-e[1] * sgn for e in good), default=0.0)
        sides = [1 if e[1] > radius / 2 else -1 if e[1] < -radius / 2 else 0 for e in good]
        sides = [s for s in sides if s]
        swings = sum(1 for a, b in zip(sides, sides[1:]) if a != b)
        late = [e[0] for e in good if e[2] > radius]
        settle = late[-1] if late else 0.0
        # still wobbling long after the stop? (0.7 s after it until the next move)
        rest = []
        for r in rows[i:]:
            if float(r["t"]) - t0 < 0.7:
                continue
            if abs(float(r["inj_vpan"])) + abs(float(r["inj_vtilt"])) > 1:
                break
            rest.append(r)
        wob = []
        for k in ("cmd_pan", "cmd_tilt"):
            c = [float(r[k]) for r in rest]
            d = [b - a for a, b in zip(c, c[1:]) if abs(b - a) > 0.3]
            wob.append(f"{(max(c) - min(c)) if c else 0:5.1f}/{sum(1 for a, b in zip(d, d[1:]) if a * b < 0):3d}")
            totals[k] += sum(1 for a, b in zip(d, d[1:]) if a * b < 0)
        print(f"  {'pan' if axis == 0 else 'tilt':4s} {v:+6.0f} {peak:6.1f} {swings:6d} {settle:6.2f}s  {wob[0]:>22s} {wob[1]:>17s}  {','.join(sorted(states))}")
    print(f"  total rest flips: pan {totals['cmd_pan']}, tilt {totals['cmd_tilt']}")


if __name__ == "__main__":
    main()
