"""Virtual ball motion on top of a real, still ball (hardware-in-the-loop test).

The ball lies still; every detection is shifted by a known offset o(t) (servo
µs). The tracker then sees exactly the picture it would get if the ball had
moved by o(t): when the camera turns, the real ball's pixel moves with it and
the shift rides on top. Real servos, real camera delay, real detection noise
-- but a repeatable, exactly known ball path.
    python3 -m tracker.track --no-laser --inject stopgo --log /tmp/x.csv
"""
import math


def stopgo(t, speeds=(400, 800, 1200), dist=250.0, rest=1.6, start=2.0):
    """go `dist` at constant speed, stop dead, rest; then back. Pan, then tilt,
    for each speed. Returns (pan offset, tilt offset, moving-flag)."""
    t -= start
    if t < 0:
        return 0.0, 0.0, False
    for axis in (0, 1):
        for v in speeds:
            go = dist / v
            for sign in (1, -1):
                if t < go:
                    s = v * t if sign > 0 else dist - v * t
                    return (s, 0.0, True) if axis == 0 else (0.0, -s, True)   # tilt goes down (cap)
                t -= go
                if t < rest:
                    s = dist if sign > 0 else 0.0
                    return (s, 0.0, False) if axis == 0 else (0.0, -s, False)
                t -= rest
    return 0.0, 0.0, None   # finished


def circle(t, r=150.0, hz=(0.4, 0.6, 0.8), secs=6.0, start=2.0):
    t -= start
    if t < 0:
        return 0.0, 0.0, False
    for f in hz:
        if t < secs:
            w = 2 * math.pi * f
            return r * math.cos(w * t) - r, r * math.sin(w * t), True
        t -= secs
    return 0.0, 0.0, None


PATTERNS = {"stopgo": stopgo, "circle": circle}


def velocity(fn, t, h=0.002):
    a, b = fn(t - h), fn(t + h)
    return (b[0] - a[0]) / (2 * h), (b[1] - a[1]) / (2 * h)
