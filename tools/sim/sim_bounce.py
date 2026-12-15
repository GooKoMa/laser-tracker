import sys, math, random
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..'))
from tracker.control import Tracker, LEGACY
def bounce_path(v, wall=1800, start=1400, y=1450, t_end=4.0):
    # moves right at v, bounces off wall (keeps 80% speed), goes back left
    def f(t):
        x = start + v * t
        if x > wall:
            back = (x - wall) * 0.8
            x = wall - back
        return x, y
    return f
def run(name, path, T=4.0):
    random.seed(3); trk = Tracker(LEGACY); dt = 1/30; pan = tilt = 1500.0; hist = [(1500.0, 1500.0)] * 3; t = 0
    errs = []; states = {}; trans = []; prev = None
    while t < T:
        bx, by = path(t); cp, ct = hist[-3]; a = dt / (0.07 + dt); pan += a * (cp - pan); tilt += a * (ct - tilt)
        px = 160 + (bx - pan) * trk.c['kx'] + random.gauss(0, 1); py = 120 - (by - tilt) * trk.c['ky'] + random.gauss(0, 1)
        vis = 0 <= px < 320 and 0 <= py < 240
        p, ti, _ = trk.step([{"x": px, "y": py, "r": 30, "area": 2700, "fill": 0.95, "contrast": 1.0}] if vis else [], dt)
        hist.append((p, ti)); states[trk.state] = states.get(trk.state, 0) + 1
        if trk.state != prev: trans.append(f"{t:.2f}{trk.state[0]}"); prev = trk.state
        if t > 0.5: errs.append(abs(bx - pan))
        t += dt
    print(f"{name:26s} rms={math.sqrt(sum(e*e for e in errs)/len(errs)):6.1f}us max={max(errs):6.1f} states={states} {' '.join(trans)}")
for v in (200, 400, 600, 800):
    run(f"bounce v={v}us/s", bounce_path(v))
print("--- two walls (1150 / 1800), ball keeps 85% speed per bounce, 6 s ---")
def box_path(v, lo=1150, hi=1800, start=1400, y=1450):
    # integrate with reflections
    import functools
    @functools.lru_cache(None)
    def state(n):
        if n == 0: return (start, v)
        x, vv = state(n - 1); x += vv / 300.0
        if x > hi: x = hi - (x - hi); vv = -abs(vv) * 0.85
        if x < lo: x = lo + (lo - x); vv = abs(vv) * 0.85
        return (x, vv)
    return lambda t: (state(int(t * 300))[0], y)
import sys; sys.setrecursionlimit(10000)
for v in (400, 600, 800, 1000):
    run(f"box v={v}us/s", box_path(v), T=6.0)
