"""Tracking logic without hardware: detections in, servo pulses + laser state out.

Coordinates
-----------
Everything is expressed in servo-pulse units (µs). A ball seen at pixel (bx, by)
while the servos sit at (pan, tilt) is at "world" direction

    wx = pan  + (bx - CX) / KX        (ball right of centre -> larger pan)
    wy = tilt - (by - CY) / KY        (ball above centre   -> larger tilt)

KX, KY were measured with tools/dirmap.py (full sensor view: pan +110µs moved
the picture 45px; the old centre-crop view moved 121px).
Working in these units means the Kalman filter sees the ball's own motion, not
the camera's.

The servos do not jump to a new command: they lag (servo_tau) and the frame we
get was exposed a little earlier (cam_delay_frames). (pan, tilt) above must be
where the camera really pointed when the frame was taken, so a small model of
that lag runs alongside. Using the commanded value instead makes a still ball
look like it is moving, and the loop runs away.

States
------
SEARCH: no ball. Laser off. search.Searcher looks at the predicted spot first,
        then sweeps the whole servo range view by view (see search.py).
TRACK : ball detected this frame. Laser on.
COAST : ball hidden for a moment. Keep following the Kalman prediction,
        laser on, for at most coast_s, then SEARCH.
"""
import math
from collections import deque

from .kalman import Kalman1D, KalmanCA
from .search import Searcher

DEFAULTS = {
    "cx": 160.0, "cy": 120.0,          # picture centre (camera axis)
    "aim_x": None, "aim_y": None,      # pixel to put the ball on (laser dot); None = centre
    "kx": 0.411, "ky": 0.389,        # px per µs (tools/dirmap.py, full-sensor camera view)
    "pan_center": 1500, "tilt_center": 1500,
    "pan_min": 1000, "pan_max": 2000,
    "tilt_min": 1100, "tilt_max": 1650,  # tilt up = larger; cap keeps the laser low
    "kp": 10.0, "ki": 1.0, "kd": 0.15,   # PID on angle error (1/s, 1/s², -)
    "ff": 1.0,                       # feed-forward of the ball's Kalman speed
    "max_rate": 2500.0,              # µs/s servo slew limit
    "deadband": 2.0,                 # µs; ignore smaller errors (stops jitter)
    # Hold: a servo ignores pulse changes smaller than its dead zone (and the PCA9685
    # only has 4.9 µs steps). Tiny corrections then make the model think the camera
    # moved when it did not -> fake ball speed -> hunting. So when the ball sits near
    # the picture centre and is not moving, stop changing the command at all.
    # Decided from the real pixel offset, not the model. Enter/leave limits differ
    # so it does not flicker. Offsets in µs (1 px ≈ 2.5 µs).
    "hold_in_err": 5.0, "hold_in_vel": 40.0,     # enter: offset < 5 µs and speed < 40 µs/s
    "hold_out_err": 10.0, "hold_out_vel": 100.0,  # leave: offset > 10 µs or speed > 100 µs/s
    "hold_settle": 3.0,              # enter only when the servo has finished moving (model, µs)
    "hold_calm_s": 0.0,              # enter only after the enter conditions held this long
    "hold_fix_s": 0.5,               # held but still off by > hold_in_err this long -> correct once more
    "lead_s": 0.06,                  # aim this far ahead (camera + servo delay)
    "coast_s": 0.4,                  # how long to trust the prediction alone
    "acquire_frames": 2,             # consecutive sightings before locking on
    "track_min_fill": 0.35,          # looser roundness near the prediction (motion blur)
    "acquire_min_fill": 0.55,        # roundness needed to start tracking (= HSV min_fill)
    "acquire_min_contrast": 0.6,     # ring around it must be mostly a different colour
    "track_ok_fill": 0.5,            # while tracking: below this roundness ...
    "track_ok_contrast": 0.4,        # ... or this contrast the target is "suspicious"
    "suspect_s": 1.0,                # suspicious this long -> drop it and search
    "maneuver_pos_std": 60.0,        # bounce: how much to loosen the position estimate (µs)
    "maneuver_vel_std": 800.0,       # bounce: how much to loosen the speed estimate (µs/s)
    "accel_std": 1500.0, "meas_std": 3.0,  # accel: ball may turn sharply (sim-tuned)
    # "cv" = straight-line prediction, "ca" = also learns the turn (curves). On the
    # real arena (2026-12-15, ball rolled in circles): cv 22% -> ca 51% of frames on
    # the ball. jerk_std 40000 made the pan axis shake around a still ball -> keep 20000.
    # "hybrid" = cv for position/speed + only the SIDEWAYS part of a ca filter's
    # acceleration (turning). Pure "ca" also learned braking: a ball that stopped
    # dead made the aim swing back and forth (virtual stop test: 26 -> 1 swings at
    # rest), while circles need the turn (virtual circles 500-800us/s: cv 17%, ca 66%).
    "kf_model": "hybrid",
    "jerk_std": 20000.0, "acc_tau": 0.5,  # ca/hybrid: how fast the turn may change, how long it lasts
    "turn_speed": (150.0, 350.0),    # hybrid: use the turn from 0 at this speed (us/s) to full at this
    # speed estimate: calm (accel_std) when the ball is slow or still, quick
    # (accel_std_moving) once it is clearly moving -- same speed band as turn_speed.
    # Hardware, virtual balls: 6000 always = circles 79% but a stopped ball made the
    # aim wobble; 1500 always = calm but circles lag.
    "accel_std_moving": 6000.0,
    "i_limit": 40.0,                 # anti-windup (µs·s)
    "servo_tau": 0.05,               # s; servo first-order response time
    "cam_delay_frames": 1,           # frames between a command and the frame that shows it
    # measured model (tools/sysid.py) per axis [pan, tilt]; when set, replaces the
    # two lines above: a command sent at t shows in the frame read at t + seen_delay,
    # then follows with time constant seen_tau
    # Measured: pan 55 ms dead / 5 ms, tilt 35 ms / 25 ms (backlash ±5 / ±11 µs).
    # Delay +10 ms margin: a model FASTER than the real servo makes it oscillate;
    # the old guess (cam_delay_frames 1 + servo_tau 0.05 ≈ 117 ms) made the laser trail.
    "seen_delay": [0.065, 0.045], "seen_tau": [0.005, 0.025],
    "proc_s": 0.012,                 # frame read -> command sent (processing)
    "drive": True,                   # False = watch only (--no-servo): aim stays put
    # Backlash compensation (tools/deadzone.py, 100 Hz): the real servo trails the
    # command by this much in each direction, and stands still while a reversal
    # crosses the gap. Send command + lag in the direction of travel so the servo
    # is where we want at once. Tilt trails more going down (weight).
    "comp": True,
    "pan_lag_up": 5.0, "pan_lag_down": 5.0,
    "tilt_lag_up": 5.0, "tilt_lag_down": 13.0,
    "comp_switch": 1.5,              # µs the wanted position must come back before we call it a reversal
}


# the servo model the older simulations (tools/sim/sim_*.py except sim_real) were built on
LEGACY = {"seen_delay": None, "kf_model": "cv", "accel_std_moving": 0}


class PID:
    def __init__(self, kp, ki, kd, i_limit):
        self.kp, self.ki, self.kd, self.i_limit = kp, ki, kd, i_limit
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev = None

    def step(self, e, dt):
        self.i = max(-self.i_limit, min(self.i_limit, self.i + e * dt))
        d = 0.0 if self.prev is None or dt <= 0 else (e - self.prev) / dt
        self.prev = e
        return self.kp * e + self.ki * self.i + self.kd * d


class Tracker:
    def __init__(self, cfg=None):
        self.c = dict(DEFAULTS)
        if cfg:
            self.c.update(cfg)
        c = self.c
        self.pan = float(c["pan_center"])
        self.tilt = float(c["tilt_center"])
        # modelled pose of the camera when the current frame was exposed
        self.seen = [self.pan, self.tilt]
        self.cmd_hist = deque([(self.pan, self.tilt)] * (int(c["cam_delay_frames"]) + 1),
                              maxlen=int(c["cam_delay_frames"]) + 1)
        self.t = 0.0
        self.cmd_times = deque([(-1.0, self.pan, self.tilt)], maxlen=60)  # (time sent, pan, tilt)
        if c["kf_model"] == "ca":
            self.kf = [KalmanCA(c["jerk_std"], c["meas_std"], c["acc_tau"]) for _ in range(2)]
        else:
            self.kf = [Kalman1D(c["accel_std"], c["meas_std"]) for _ in range(2)]
        # hybrid: a second filter per axis only to measure how the path bends
        self.kfa = ([KalmanCA(c["jerk_std"], c["meas_std"], c["acc_tau"]) for _ in range(2)]
                    if c["kf_model"] == "hybrid" else [])
        self.pid = [PID(c["kp"], c["ki"], c["kd"], c["i_limit"]) for _ in range(2)]
        # search grid = 80% of what one frame covers, so neighbouring looks overlap
        scfg = {"view_pan": 0.8 * 2 * c["cx"] / c["kx"], "view_tilt": 0.8 * 2 * c["cy"] / c["ky"]}
        scfg.update(cfg or {})
        self.searcher = Searcher((c["pan_min"], c["pan_max"], c["tilt_min"], c["tilt_max"]), scfg)
        self.searcher.start(None, (self.pan, self.tilt))
        self.state = "SEARCH"
        self.missed_s = 0.0
        self.acq = []  # recent sightings while SEARCH
        self.suspect = 0.0  # how long the tracked target has looked un-ball-like
        self.maneuver = False  # this frame's ball was found far from the prediction
        self.hold = [False, False]  # per axis: aim is good, command frozen
        self.hold_off_s = [0.0, 0.0]  # how long a held axis has been a bit off centre
        self.calm_s = [0.0, 0.0]  # how long the enter conditions have held
        self.last = None  # last chosen blob (pixels), for drawing
        self.dir = [0, 0]         # per axis: +1 moving up, -1 moving down, 0 unknown
        self.extreme = [self.pan, self.tilt]  # furthest wanted position in the current direction

    # --- servo output with backlash compensation -----------------------------
    def servo_out(self):
        """Pulse to actually send for each axis. self.pan / self.tilt are where we
        want the camera; this adds the lag of the current direction of travel."""
        c = self.c
        out = []
        for i, (want, name) in enumerate(((self.pan, "pan"), (self.tilt, "tilt"))):
            if not c["comp"]:
                out.append(want)
                continue
            d, ext, sw = self.dir[i], self.extreme[i], c["comp_switch"]
            if d > 0:
                ext = max(ext, want)
                if want < ext - sw:
                    d, ext = -1, want
            elif d < 0:
                ext = min(ext, want)
                if want > ext + sw:
                    d, ext = 1, want
            elif abs(want - ext) > sw:  # first clear move decides the direction
                d, ext = (1 if want > ext else -1), want
            self.dir[i], self.extreme[i] = d, ext
            lag = c[f"{name}_lag_up"] if d > 0 else c[f"{name}_lag_down"] if d < 0 else 0.0
            lo, hi = (c["pan_min"], c["pan_max"]) if i == 0 else (c["tilt_min"], c["tilt_max"])
            out.append(max(lo, min(hi, want + d * lag)))
        return out

    # --- coordinate helpers -------------------------------------------------
    def to_world(self, bx, by):
        c = self.c
        return self.seen[0] + (bx - c["cx"]) / c["kx"], self.seen[1] - (by - c["cy"]) / c["ky"]

    def to_pixel(self, wx, wy):
        c = self.c
        return c["cx"] + (wx - self.seen[0]) * c["kx"], c["cy"] - (wy - self.seen[1]) * c["ky"]

    def predicted_pixel(self):
        if not self.kf[0].ready:
            return None
        return self.to_pixel(self.kf[0].pos, self.kf[1].pos)

    # --- main step ----------------------------------------------------------
    def step(self, blobs, dt):
        """blobs: candidate list from detect.candidates (pixels, best first).
        Returns (pan_us, tilt_us, laser_on)."""
        c = self.c
        # where was the camera pointing for this frame?
        self.t += dt
        if c["seen_delay"] is not None:
            # integrate the servo model over the last frame in 2 ms steps: each
            # moment follows the command that was sent seen_delay earlier
            n = max(1, int(round(dt / 0.002)))
            h = dt / n
            hist = list(self.cmd_times)
            for i in range(2):
                tau = c["seen_tau"][i]
                a = 1.0 - math.exp(-h / tau) if tau > 0 else 1.0
                j, y = 0, self.seen[i]
                for k in range(n):
                    tq = self.t - dt + (k + 1) * h - c["seen_delay"][i]
                    while j + 1 < len(hist) and hist[j + 1][0] <= tq:
                        j += 1
                    y += a * (hist[j][1 + i] - y)
                self.seen[i] = y
        else:
            a = dt / (c["servo_tau"] + dt)
            old = self.cmd_hist[0]
            for i in range(2):
                self.seen[i] += a * (old[i] - self.seen[i])
        if c["accel_std_moving"] and self.kf[0].ready and isinstance(self.kf[0], Kalman1D):
            lo, hi = c["turn_speed"]
            sp = math.hypot(self.kf[0].vel, self.kf[1].vel)
            w = min(1.0, max(0.0, (sp - lo) / (hi - lo)))
            a = c["accel_std"] + w * (c["accel_std_moving"] - c["accel_std"])
            for kf in self.kf:
                kf.accel_var = a * a
        for kf in self.kf + self.kfa:
            kf.predict(dt)

        self.maneuver = False
        chosen = self._choose(blobs)
        self.last = chosen
        if chosen is not None:
            wx, wy = self.to_world(chosen["x"], chosen["y"])
            if self.state == "SEARCH":
                self.suspect = 0.0
                for kf, z in zip(self.kf + self.kfa, (wx, wy) * 2):
                    kf.reset(z)
                for p in self.pid:
                    p.reset()
            else:
                if self.maneuver:   # bounced / turned sharply: let the filter re-learn the speed
                    for kf in self.kf + self.kfa:
                        kf.inflate(c["maneuver_pos_std"], c["maneuver_vel_std"])
                    for pid in self.pid:
                        pid.i = 0.0
                for kf, z in zip(self.kf + self.kfa, (wx, wy) * 2):
                    kf.update(z)
            self.state = "TRACK"
            self.missed_s = 0.0
            con = chosen.get("contrast")
            odd = chosen["fill"] < c["track_ok_fill"] or (con is not None and con < c["track_ok_contrast"])
            self.suspect = self.suspect + dt if odd else max(0.0, self.suspect - dt)
            if self.suspect > c["suspect_s"]:
                # been following something that does not look like a ball -> let go
                self.suspect = 0.0
                self.state = "SEARCH"
                self.acq.clear()
                self.searcher.start(None, (self.pan, self.tilt))
        elif self.state in ("TRACK", "COAST"):
            self.missed_s += dt
            self.state = "COAST" if self.missed_s <= c["coast_s"] else "SEARCH"
            if self.state == "SEARCH":
                self.acq.clear()
                lead = self.searcher.c["seed_lead_s"]
                self.searcher.start((self.kf[0].ahead(lead), self.kf[1].ahead(lead)), (self.pan, self.tilt))
        else:
            self.missed_s += dt

        if not c["drive"]:
            pass
        elif self.state in ("TRACK", "COAST"):
            self._drive(dt, chosen)
        else:
            self.pan, self.tilt = self.searcher.step(self.pan, self.tilt, dt)
        self.cmd_hist.append((self.pan, self.tilt))
        self.cmd_times.append((self.t + c["proc_s"], self.pan, self.tilt))
        return self.pan, self.tilt, self.state in ("TRACK", "COAST")

    def _choose(self, blobs):
        c = self.c
        if self.state == "SEARCH":
            # need the same ball in a few consecutive frames before locking on
            strict = [b for b in blobs if b["fill"] >= c["acquire_min_fill"]
                      and (b.get("contrast", 1.0) is None or b.get("contrast", 1.0) >= c["acquire_min_contrast"])]
            if not strict:
                self.acq.clear()
                return None
            b = strict[0]
            w = self.to_world(b["x"], b["y"])
            if self.acq and math.dist(w, self.acq[-1]) > 40:
                self.acq.clear()
            self.acq.append(w)
            if len(self.acq) >= c["acquire_frames"]:
                self.acq.clear()
                return b
            return None
        # tracking: nearest believable blob to the prediction
        px, py = self.kf[0].pos, self.kf[1].pos
        gate = max(25.0, self.kf[0].gate(), self.kf[1].gate())
        best, best_d = None, gate
        for b in blobs:
            if b["fill"] < c["track_min_fill"]:
                continue
            d = math.dist(self.to_world(b["x"], b["y"]), (px, py))
            if d < best_d:
                best, best_d = b, d
        if best is None:
            # nothing where the ball should be. A clearly ball-like object elsewhere in
            # the picture means the ball changed direction (wall bounce): take it at once.
            for b in blobs:
                if b["fill"] >= c["acquire_min_fill"] and (b.get("contrast", 1.0) is None
                                                          or b.get("contrast", 1.0) >= c["acquire_min_contrast"]):
                    self.maneuver = True
                    return b
        return best

    def aim_offset(self):
        """How far (µs) the servo must stay away from the ball so that the ball
        sits on the aim pixel instead of the picture centre."""
        c = self.c
        ax = c["cx"] if c["aim_x"] is None else c["aim_x"]
        ay = c["cy"] if c["aim_y"] is None else c["aim_y"]
        return (ax - c["cx"]) / c["kx"], -(ay - c["cy"]) / c["ky"], ax, ay

    def _update_hold(self, chosen, dt):
        c = self.c
        if chosen is None or self.state != "TRACK" or self.maneuver:
            self.hold = [False, False]
            self.calm_s = [0.0, 0.0]
            return
        # real offset of the ball from the picture centre, in µs
        _, _, ax, ay = self.aim_offset()
        off = ((chosen["x"] - ax) / c["kx"], (ay - chosen["y"]) / c["ky"])
        cmd = (self.pan, self.tilt)
        for i in range(2):
            v = abs(self.kf[i].vel)
            if self.hold[i]:
                self.hold_off_s[i] = self.hold_off_s[i] + dt if abs(off[i]) > c["hold_in_err"] else 0.0
                if (abs(off[i]) > c["hold_out_err"] or v > c["hold_out_vel"]
                        or self.hold_off_s[i] > c["hold_fix_s"]):
                    self.hold[i] = False
            elif (abs(off[i]) < c["hold_in_err"] and v < c["hold_in_vel"]
                  and abs(cmd[i] - self.seen[i]) < c["hold_settle"]):
                self.calm_s[i] += dt
                if self.calm_s[i] >= c["hold_calm_s"]:
                    self.hold[i] = True
                    self.hold_off_s[i] = 0.0
            else:
                self.calm_s[i] = 0.0
            if self.hold[i]:
                self.calm_s[i] = 0.0

    def turn(self, t):
        """hybrid: extra position / speed t seconds ahead because the path bends.
        Only the acceleration across the motion counts (braking is ignored), and
        only when the ball is clearly moving (direction known)."""
        if not self.kfa or not self.kf[0].ready:
            return (0.0, 0.0), (0.0, 0.0)
        vx, vy = self.kf[0].vel, self.kf[1].vel
        sp = math.hypot(vx, vy)
        lo, hi = self.c["turn_speed"]
        w = min(1.0, max(0.0, (sp - lo) / (hi - lo)))
        if w <= 0:
            return (0.0, 0.0), (0.0, 0.0)
        ux, uy = vx / sp, vy / sp
        ax, ay = self.kfa[0].acc, self.kfa[1].acc
        along = ax * ux + ay * uy
        px, py = (ax - along * ux) * w, (ay - along * uy) * w   # sideways part
        dv, dp = self.kfa[0]._fade(t)
        return (px * dp, py * dp), (px * dv, py * dv)

    def _drive(self, dt, chosen=None):
        c = self.c
        self._update_hold(chosen, dt)
        shift = self.aim_offset()[:2]
        out = []
        turn_p, turn_v = self.turn(c["lead_s"])
        for axis, (kf, pid) in enumerate(zip(self.kf, self.pid)):
            cur = self.pan if axis == 0 else self.tilt
            if self.hold[axis]:
                pid.prev = None  # no derivative kick when we start moving again
                out.append(cur)
                continue
            target = kf.ahead(c["lead_s"]) + turn_p[axis] - shift[axis]
            e = target - cur
            if abs(e) < c["deadband"]:
                e = 0.0
            rate = pid.step(e, dt) + c["ff"] * (kf.vel_ahead(c["lead_s"]) + turn_v[axis])
            rate = max(-c["max_rate"], min(c["max_rate"], rate))
            out.append(cur + rate * dt)
        self.pan = max(c["pan_min"], min(c["pan_max"], out[0]))
        self.tilt = max(c["tilt_min"], min(c["tilt_max"], out[1]))

