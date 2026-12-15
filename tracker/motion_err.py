"""Aim error of a moving ball, split along its motion (no numpy-free deps).

Input per frame: time, aim error (ball - laser, µs, +pan/+tilt) and the
ball's velocity (µs/s). The error is split into
  lag    : along the motion; + = laser behind the ball
  inward : across the motion; + = laser on the outside of the curve, i.e. the
           ball is towards the centre of the turn (what a straight-line
           predictor does on a circle)
Used by tools/analyze_track.py (real logs) and tools/sim/sim_circle.py.
"""
import math


def split(rows, smooth=3):
    """rows: list of (t, ex, ey, vx, vy). Returns list of dicts per frame."""
    out = []
    n = len(rows)
    for i, (t, ex, ey, vx, vy) in enumerate(rows):
        sp = math.hypot(vx, vy)
        d = {"t": t, "err": math.hypot(ex, ey), "speed": sp, "lag": None, "inward": None, "turn": None}
        if sp > 1e-6:
            ux, uy = vx / sp, vy / sp
            d["lag"] = ex * ux + ey * uy
            # turning direction from the velocity change around this frame
            a, b = max(0, i - smooth), min(n - 1, i + smooth)
            if rows[b][0] > rows[a][0]:
                dt = rows[b][0] - rows[a][0]
                ax, ay = (rows[b][3] - rows[a][3]) / dt, (rows[b][4] - rows[a][4]) / dt
                an = -ax * uy + ay * ux          # sideways acceleration (left of motion = +)
                d["turn"] = an
                side = ex * -uy + ey * ux        # error to the left of the motion
                d["inward"] = side if an >= 0 else -side
        out.append(d)
    return out


def table(frames, radius_us, bins=(0, 150, 300, 500, 800, 1200, 2000, 1e9)):
    """Per speed band: frames, hit %, mean |err|, mean lag, mean inward."""
    lines = []
    for lo, hi in zip(bins, bins[1:]):
        sel = [f for f in frames if lo <= f["speed"] < hi]
        if not sel:
            continue
        hit = sum(f["err"] < radius_us for f in sel) / len(sel)
        lag = [f["lag"] for f in sel if f["lag"] is not None]
        inw = [f["inward"] for f in sel if f["inward"] is not None]
        lines.append({
            "band": f"{lo:.0f}-{hi:.0f}" if hi < 1e8 else f"{lo:.0f}+",
            "n": len(sel), "hit": hit,
            "err": sum(f["err"] for f in sel) / len(sel),
            "lag": sum(lag) / len(lag) if lag else float("nan"),
            "inward": sum(inw) / len(inw) if inw else float("nan"),
        })
    return lines


def print_table(lines, radius_us, title=""):
    if title:
        print(title)
    print(f"  {'speed us/s':>11s} {'frames':>6s} {'hit%':>5s} {'|err|':>6s} {'lag':>6s} {'inward':>6s}   (ball radius {radius_us:.0f}us)")
    for L in lines:
        print(f"  {L['band']:>11s} {L['n']:6d} {100 * L['hit']:5.0f} {L['err']:6.1f} {L['lag']:+6.1f} {L['inward']:+6.1f}")
