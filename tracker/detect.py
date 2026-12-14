"""Orange ball detection: HSV threshold -> clean-up -> pick the best round blob."""
import json
import math
import os

import cv2
import numpy as np

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "vision.json")

# OpenCV hue runs 0..179. h_lo > h_hi means the range wraps past red (e.g. 172..25).
DEFAULT_HSV = {
    "h_lo": 0, "h_hi": 25,
    "s_lo": 120, "s_hi": 255,
    "v_lo": 80, "v_hi": 255,
    "min_area": 60,     # px at 320x240; smaller blobs (laser dot, specks) are ignored
    "min_fill": 0.55,   # blob area / enclosing-circle area; 1.0 = perfect disc
}


def load_config(path=CONFIG_PATH):
    cfg = {"hsv": dict(DEFAULT_HSV), "camera": None}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        cfg["hsv"].update(saved.get("hsv", {}))
        cfg["camera"] = saved.get("camera")
    return cfg


def save_config(cfg, path=CONFIG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def make_mask(hsv_img, p):
    lo_s, hi_s = p["s_lo"], p["s_hi"]
    lo_v, hi_v = p["v_lo"], p["v_hi"]
    if p["h_lo"] <= p["h_hi"]:
        mask = cv2.inRange(hsv_img, (p["h_lo"], lo_s, lo_v), (p["h_hi"], hi_s, hi_v))
    else:  # wraps around red
        mask = cv2.inRange(hsv_img, (p["h_lo"], lo_s, lo_v), (179, hi_s, hi_v))
        mask |= cv2.inRange(hsv_img, (0, lo_s, lo_v), (p["h_hi"], hi_s, hi_v))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)


def candidates(bgr, p, min_fill=None):
    """Return (blobs, mask): every blob big enough and round enough, best first.

    Each blob = dict(x, y, r, area, fill). Only outer contours are used, so the
    bright laser dot (a hole inside the ball) does not split or shrink the ball.
    min_fill overrides p["min_fill"] (a fast ball smears into an oval).
    """
    min_fill = p["min_fill"] if min_fill is None else min_fill
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = make_mask(hsv, p)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < p["min_area"]:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        fill = area / (math.pi * r * r + 1e-6)
        if fill < min_fill:
            continue
        blobs.append({"x": float(x), "y": float(y), "r": float(r), "area": float(area), "fill": float(fill)})
    blobs.sort(key=lambda b: b["area"] * b["fill"], reverse=True)
    return blobs, mask


def detect(bgr, p):
    """Return (ball, mask). ball = the best blob or None."""
    blobs, mask = candidates(bgr, p)
    return (blobs[0] if blobs else None), mask


def _hue_unwrap(h, ref):
    """Hue as a signed distance-friendly value near ref (handles the 179->0 wrap)."""
    d = (h.astype(np.int32) - int(ref) + 90) % 180 - 90
    return int(ref) + d


def measure_ball(bgr, x, y):
    """Auto-measure the ball the user clicked on.

    1. Grow the region around the click: pixels of similar hue that are clearly
       coloured (S > 150) and connected to the click = the ball. The region must
       be round (a wood strip is not), otherwise the click is rejected.
    2. Ball pixels (edge trimmed) give the colour range.
    3. Everything else in the picture is background; among background pixels
       of the same hue (wood!), find how saturated they get. The saturation
       threshold goes halfway between background and ball.
    Returns a dict of statistics, or None if the click was not on something coloured.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    x, y = max(0, min(w - 1, x)), max(0, min(h - 1, y))
    # click may land on the laser's white spot: use the most saturated pixel nearby as seed
    y0, y1, x0, x1 = max(0, y - 6), min(h, y + 7), max(0, x - 6), min(w, x + 7)
    win = hsv[y0:y1, x0:x1]
    iy, ix = np.unravel_index(np.argmax(win[..., 1]), win.shape[:2])
    sy, sx = y0 + iy, x0 + ix
    ref_h = int(hsv[sy, sx, 0])
    if hsv[sy, sx, 1] < 150:
        return None
    hue = _hue_unwrap(hsv[..., 0], ref_h)
    loose = ((np.abs(hue - ref_h) <= 15) & (hsv[..., 1] > 150) & (hsv[..., 2] > 50)).astype(np.uint8)
    loose = cv2.morphologyEx(loose, cv2.MORPH_CLOSE, _KERNEL)  # fill pinholes (laser spot)
    n, labels = cv2.connectedComponents(loose)
    comp = (labels == labels[sy, sx]).astype(np.uint8)
    if labels[sy, sx] == 0 or comp.sum() < 30:
        return None
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    _, r = cv2.minEnclosingCircle(c)
    if cv2.contourArea(c) / (math.pi * r * r + 1e-6) < 0.5 or comp.sum() > 0.25 * h * w:
        return None  # not ball-shaped
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    core = cv2.erode(comp, k5)                       # skip the edge (mixed with background)
    if core.sum() < 20:
        core = comp
    bg = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) == 0

    b = hsv[core > 0].astype(np.int32)
    bh = hue[core > 0]
    h_lo, h_hi = int(np.percentile(bh, 1)), int(np.percentile(bh, 99))
    s_ball = int(np.percentile(b[:, 1], 2))
    v_ball = int(np.percentile(b[:, 2], 1))
    # background pixels that would pass the hue test -> how saturated can they get?
    bgh = hue[bg]
    same_hue = (bgh >= h_lo - 3) & (bgh <= h_hi + 3)
    bg_s = hsv[..., 1][bg][same_hue]
    s_bg = int(np.percentile(bg_s, 99.5)) if bg_s.size > 50 else 0
    return {"h": (h_lo, h_hi), "s_ball": s_ball, "s_bg": s_bg, "v_ball": v_ball,
            "area": int(comp.sum()), "seed": (int(sx), int(sy))}


def thresholds_from(measures, p, h_margin=3):
    """Combine one or more measure_ball() results into threshold values (returns new p)."""
    h_lo = min(m["h"][0] for m in measures) - h_margin
    h_hi = max(m["h"][1] for m in measures) + h_margin
    s_ball = min(m["s_ball"] for m in measures)
    s_bg = max(m["s_bg"] for m in measures)
    v_ball = min(m["v_ball"] for m in measures)
    p = dict(p)
    p["h_lo"] = h_lo + 180 if h_lo < 0 else h_lo
    p["h_hi"] = min(179, h_hi) if h_hi >= 0 else h_hi + 180
    # halfway between the most saturated background and the least saturated ball;
    # if they overlap, stay just under the ball
    p["s_lo"] = (s_ball + s_bg) // 2 if s_bg < s_ball else max(40, s_ball - 10)
    p["s_hi"] = 255
    p["v_lo"] = max(40, v_ball - 90)   # brightness: allow shadows (S already rejects the wood)
    p["v_hi"] = 255
    return p
