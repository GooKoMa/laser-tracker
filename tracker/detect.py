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


def detect(bgr, p):
    """Return (ball, mask). ball = dict(x, y, r, area, fill) or None.

    Only outer contours are used, so the bright laser dot (a hole inside the
    ball) does not split or shrink the ball.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = make_mask(hsv, p)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < p["min_area"]:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        fill = area / (math.pi * r * r + 1e-6)
        if fill < p["min_fill"]:
            continue
        score = area * fill
        if score > best_score:
            best_score = score
            best = {"x": float(x), "y": float(y), "r": float(r), "area": float(area), "fill": float(fill)}
    return best, mask


def sample_range(bgr, x, y, radius=6):
    """HSV percentiles of a small patch around (x, y), for auto-measuring the ball colour."""
    h, w = bgr.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    patch = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    hue = patch[:, 0]
    # hues near red split into ~175 and ~3; shift so they sit next to each other
    if (hue > 150).any() and (hue < 30).any():
        hue = np.where(hue > 150, hue - 180, hue)
    return {
        "h": (int(np.percentile(hue, 2)), int(np.percentile(hue, 98))),
        "s": (int(np.percentile(patch[:, 1], 5)), int(np.percentile(patch[:, 1], 99))),
        "v": (int(np.percentile(patch[:, 2], 5)), int(np.percentile(patch[:, 2], 99))),
    }


def range_to_hsv(samples, p, h_margin=4, s_margin=40, v_margin=50):
    """Turn one or more sample_range() results into threshold values (updates p)."""
    h_lo = min(s["h"][0] for s in samples) - h_margin
    h_hi = max(s["h"][1] for s in samples) + h_margin
    s_lo = min(s["s"][0] for s in samples) - s_margin
    v_lo = min(s["v"][0] for s in samples) - v_margin
    p = dict(p)
    p["h_lo"] = h_lo + 180 if h_lo < 0 else h_lo
    p["h_hi"] = min(179, h_hi)
    p["s_lo"] = max(40, s_lo)
    p["s_hi"] = 255
    p["v_lo"] = max(30, v_lo)
    p["v_hi"] = 255
    return p
