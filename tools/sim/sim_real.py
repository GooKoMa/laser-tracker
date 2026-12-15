"""Tracking a moving ball with servos that behave like the MEASURED ones
(tools/sysid.py, 2026-12-15): per axis a dead time, a first-order lag and a
backlash. Simulated in 1 ms steps; camera 30 fps with CAM_LAT latency.
    python3 tools/sim/sim_real.py
Error = where the ball really is - where the laser really points, every ms.
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from tracker.control import Tracker  # noqa: E402
from tracker import motion_err as M  # noqa: E402

# measured: command sent -> visible in the frame read (dead), lag, backlash
DEAD = (0.055, 0.035)
TAU = (0.005, 0.025)
BACKLASH = (5.0, 11.0)
CAM_LAT = 0.020       # part of DEAD that is the camera (exposure -> frame read)
PROC = 0.012          # frame read -> command sent
STEP_US = 10000 / 4096
BALL_R_PX = 11
H = 0.001


class Servo:
    def __init__(self, x, axis):
        self.dead = DEAD[axis] - CAM_LAT
        self.tau, self.b = TAU[axis], BACKLASH[axis]
        self.y = self.u = x
        self.cmds = [(-1.0, x)]

    def send(self, t, v):
        self.cmds.append((t, round(v / STEP_US) * STEP_US))

    def step(self, t):
        tq, c = t - self.dead, self.cmds[0][1]
        for ts, v in self.cmds:
            if ts > tq:
                break
            c = v
        if c > self.u + self.b:
            self.u = c - self.b
        elif c < self.u - self.b:
            self.u = c + self.b
        self.y += (1 - math.exp(-H / self.tau)) * (self.u - self.y)
        if len(self.cmds) > 50:
            self.cmds = self.cmds[-30:]


def run(path, vel, cfg=None, T=8.0, noise=0.6, seed=4, warm=2.0, trace=None):
    random.seed(seed)
    trk = Tracker(cfg)
    x0, y0 = path(0)
    trk.pan, trk.tilt = x0, y0
    trk.seen = [x0, y0]
    sv = [Servo(x0, 0), Servo(y0, 1)]
    hist = []          # (t, actual pan, actual tilt) for the camera's latency
    rows = []
    t, next_frame, last_frame = 0.0, 0.0, 0.0
    pending = None     # (time to send, pan, tilt)
    while t < T:
        for s in sv:
            s.step(t)
        hist.append((t, sv[0].y, sv[1].y))
        if pending and t >= pending[0]:
            sv[0].send(t, pending[1])
            sv[1].send(t, pending[2])
            pending = None
        if t >= next_frame:
            te = t - CAM_LAT                         # moment the frame shows
            k = max(0, len(hist) - 1 - int(round(CAM_LAT / H)))
            _, ap, at = hist[k]
            bx, by = path(max(0.0, te))
            ax, ay = trk.c.get("aim_x") or trk.c["cx"], trk.c.get("aim_y") or trk.c["cy"]
            px = ax + (bx - ap) * trk.c["kx"] + random.gauss(0, noise)
            py = ay - (by - at) * trk.c["ky"] + random.gauss(0, noise)
            dt = t - last_frame if t > 0 else 1 / 30
            last_frame = t
            trk.step([{"x": px, "y": py, "r": BALL_R_PX, "area": 300, "fill": 0.9, "contrast": 1.0}], dt)
            o = trk.servo_out()
            pending = (t + PROC, o[0], o[1])
            if trace is not None:
                trace.append((t, trk.pan, trk.tilt, trk.state))
            next_frame += 1 / 30
        if t > warm and int(round(t / H)) % 5 == 0:
            bx, by = path(t)
            vx, vy = vel(t)
            rows.append((t, bx - sv[0].y, by - sv[1].y, vx, vy))
        t += H
    return M.split(rows)


def circle(R, hz):
    w = 2 * math.pi * hz
    return (lambda t: (1500 + R * math.cos(w * t), 1375 + R * math.sin(w * t)),
            lambda t: (-R * w * math.sin(w * t), R * w * math.cos(w * t)))


def line(v, lo=1150, hi=1850):
    span = hi - lo

    def p(t):
        k = (v * t) % (2 * span)
        return (lo + (k if k < span else 2 * span - k), 1375.0)

    def d(t):
        k = (v * t) % (2 * span)
        return (v if k < span else -v, 0.0)
    return p, d


CASES = [("circle r150 0.5Hz", circle(150, 0.5)), ("circle r200 0.6Hz", circle(200, 0.6)),
         ("circle r200 0.9Hz", circle(200, 0.9)), ("circle r250 1.0Hz", circle(250, 1.0)),
         ("line 500us/s", line(500)), ("line 1000us/s", line(1000))]

MEASURED = {"seen_delay": list(DEAD), "seen_tau": list(TAU), "proc_s": PROC}   # exact, no margin
OLD = {"seen_delay": None, "kf_model": "cv", "accel_std_moving": 0}                                     # before 2026-12-15


def compare(variants, cases=CASES):
    radius = BALL_R_PX / Tracker().c["kx"]
    print(f"ball radius {radius:.0f}us. Each cell: hit% |err| lag inward (us)")
    print(f"{'':30s}" + "".join(f"{n} ({math.hypot(*v(0.3)):.0f}us/s)".ljust(29) for n, (p, v) in cases))
    for name, cfg in variants:
        cells = []
        for _, (p, v) in cases:
            fr = run(p, v, cfg)
            hit = sum(f["err"] < radius for f in fr) / len(fr)
            err = sum(f["err"] for f in fr) / len(fr)
            lag = sum(f["lag"] for f in fr) / len(fr)
            inw = [f["inward"] for f in fr if f["inward"] is not None]
            cells.append(f"{100 * hit:3.0f}% {err:5.1f} {lag:+5.1f} {sum(inw) / len(inw) if inw else 0:+5.1f}".ljust(29))
        print(f"{name:30s}" + "".join(cells), flush=True)


if __name__ == "__main__":
    compare([("old (117 ms guess, cv)", OLD), ("default (measured +10 ms, ca)", None)])
