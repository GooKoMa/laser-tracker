"""Finding the ball again after it is lost.

The search area is the whole servo range (no fence measurement needed). It is
split into a grid of camera views that overlap a little. Searching is
"move -> wait for the servos to settle -> look" (looking while the camera
swings smears the picture), one view at a time.

Which view next? A small belief map (simplified Bayesian search):
- each view has a score "how likely is the ball here",
- at the start the views near the predicted spot (where the ball was heading
  when it vanished) score high, the rest a low base value,
- looking at a view and not finding the ball cuts its score (miss_factor),
- scores drift back towards the base value over time (regrow_s): the ball may
  have rolled into a view we already checked,
- next view = best score minus a small cost per grid step of travel.
This gives "predicted spot -> its neighbours -> everything else" without a
hand-written sequence, and never sits on one spot forever.
"""
import math

# Grid spacing defaults; control.Tracker overrides them from kx/ky
# (full-sensor view: one 320x240 frame covers about 780 x 615 µs -> 3x3 views).
DEFAULTS = {
    "view_pan": 620.0,      # grid spacing in µs (smaller than a frame -> overlap)
    "view_tilt": 490.0,
    "settle_s": 0.15,       # wait after arriving before trusting the picture
    "look_s": 0.25,         # how long to look at each view
    "seed_lead_s": 0.3,     # extra travel added to the prediction (ball keeps rolling)
    "seed_sigma": 250.0,    # µs; how wide the "probably near the prediction" bump is
    "base": 0.2,            # score of a view we know nothing about
    "miss_factor": 0.1,     # score multiplier after looking and not finding
    "regrow_s": 6.0,        # time for a checked view to drift back towards base
    "travel_cost": 0.05,    # score per grid step of travel (independent of grid size)
    "search_rate": 2000.0,  # µs/s while moving between views
}


def _grid(lo, hi, spacing):
    n = max(1, math.ceil((hi - lo) / spacing)) + 1
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


class Searcher:
    def __init__(self, limits, cfg=None):
        self.c = dict(DEFAULTS)
        if cfg:
            self.c.update({k: v for k, v in cfg.items() if k in DEFAULTS})
        pan_min, pan_max, tilt_min, tilt_max = limits
        self.limits = limits
        self.views = [(p, t) for t in _grid(tilt_min, tilt_max, self.c["view_tilt"])
                      for p in _grid(pan_min, pan_max, self.c["view_pan"])]
        self.score = [self.c["base"]] * len(self.views)
        self.target = None
        self.target_i = None
        self.phase = "idle"   # move -> settle -> look
        self.timer = 0.0
        self.seed = None
        self.looks = 0        # views checked since start()

    def clamp(self, p, t):
        pan_min, pan_max, tilt_min, tilt_max = self.limits
        return max(pan_min, min(pan_max, p)), max(tilt_min, min(tilt_max, t))

    def start(self, seed, here):
        """seed = predicted (pan, tilt) of the ball, or None (no idea).
        here = where the camera points now. The first look is at the seed
        (or right here if there is no seed)."""
        c = self.c
        self.seed = self.clamp(*seed) if seed else self.clamp(*here)
        s2 = 2 * c["seed_sigma"] ** 2
        bump = 1.0 if seed else 0.3
        self.score = [c["base"] + bump * math.exp(-math.dist(v, self.seed) ** 2 / s2) for v in self.views]
        self.looks = 0
        self._go(self.seed, None)

    def _go(self, target, idx):
        self.target, self.target_i = target, idx
        self.phase, self.timer = "move", 0.0

    def _covered(self, centre):
        """indices of grid views that a look at `centre` also covers."""
        hp, ht = self.c["view_pan"] / 2, self.c["view_tilt"] / 2
        return [i for i, v in enumerate(self.views)
                if abs(v[0] - centre[0]) <= hp and abs(v[1] - centre[1]) <= ht]

    def _pick(self, here):
        c = self.c
        step = (c["view_pan"] + c["view_tilt"]) / 2
        best = max(range(len(self.views)),
                   key=lambda i: self.score[i] - c["travel_cost"] * math.dist(self.views[i], here) / step)
        self._go(self.views[best], best)

    @property
    def looking(self):
        return self.phase == "look"

    def step(self, pan, tilt, dt):
        """Advance the search. Returns the new (pan, tilt) command."""
        c = self.c
        k = min(1.0, dt / c["regrow_s"])
        self.score = [s + (c["base"] - s) * k if s < c["base"] else s for s in self.score]

        if self.phase == "move":
            step = c["search_rate"] * dt
            dp, dtl = self.target[0] - pan, self.target[1] - tilt
            d = math.hypot(dp, dtl)
            if d <= step:
                pan, tilt = self.target
                self.phase, self.timer = "settle", 0.0
            else:
                pan += dp / d * step
                tilt += dtl / d * step
        elif self.phase == "settle":
            self.timer += dt
            if self.timer >= c["settle_s"]:
                self.phase, self.timer = "look", 0.0
        elif self.phase == "look":
            self.timer += dt
            if self.timer >= c["look_s"]:   # looked, nothing found
                for i in self._covered(self.target):
                    self.score[i] *= c["miss_factor"]
                self.looks += 1
                self._pick((pan, tilt))
        return pan, tilt
