"""Measure how late the servos really follow a command (as the camera sees it).

Put the ball still on the board, in view, then on the Pi (tracker stopped):
    python3 tools/sysid.py [--axis both] [--amp 60]

The servo is driven through steps and sine waves around the current pose
(laser off). The ball does not move, so its pixel motion shows exactly where
the camera really points, frame by frame. A model is fitted:
    real(t) = first-order lag (tau) of the command sent `delay` seconds earlier
`delay` includes the camera (exposure, readout) and the servo dead time.
Result -> config/track.json keys servo_tau / cam_delay_frames, and lead_s.
Raw data: /tmp/sysid_<axis>.csv
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker import detect as D  # noqa: E402
from tracker import laser  # noqa: E402
from tracker.camera import Camera  # noqa: E402
from tracker.control import DEFAULTS  # noqa: E402
from tracker.servo import PCA9685  # noqa: E402

PAN, TILT = 0, 1


def pattern(t, amp):
    """command offset (µs) at time t: steps, then sines of rising frequency."""
    steps = [0, amp, 0, -amp, 0, amp / 2, -amp / 2, 0]
    if t < len(steps) * 0.7:
        return steps[int(t / 0.7)]
    t -= len(steps) * 0.7
    for hz, secs in ((0.5, 4.0), (1.0, 3.0), (2.0, 2.0), (3.0, 1.5)):
        if t < secs:
            return amp * math.sin(2 * math.pi * hz * t)
        t -= secs
    return None


H = 0.002  # simulation step (s)


def response(cmd_t, cmd_v, t_end, tau):
    """first-order response to the step-wise command on a fine time grid."""
    ys, y, j, n = [], cmd_v[0], 0, int(t_end / H) + 2
    a = H / (tau + H)
    for k in range(n):
        t = k * H
        while j + 1 < len(cmd_t) and cmd_t[j + 1] <= t:
            j += 1
        y += a * (cmd_v[j] - y)
        ys.append(y)
    return ys


def sample(ys, times, delay):
    out = []
    for tt in times:
        x = (tt - delay) / H
        k = max(0, min(len(ys) - 2, int(x)))
        f = min(1.0, max(0.0, x - k))
        out.append(ys[k] * (1 - f) + ys[k + 1] * f)
    return out


def simulate(cmd_t, cmd_v, times, delay, tau):
    return sample(response(cmd_t, cmd_v, times[-1], tau), times, delay)


def fit(cmd_t, cmd_v, times, real):
    best = None
    for tau_ms in range(5, 205, 5):
        ys = response(cmd_t, cmd_v, times[-1], tau_ms / 1000)
        for d_ms in range(0, 205, 5):
            sim = sample(ys, times, d_ms / 1000)
            err = sum((a - b) ** 2 for a, b in zip(sim, real)) / len(real)
            if best is None or err < best[0]:
                best = (err, d_ms / 1000, tau_ms / 1000)
    return best


def run_axis(axis, cam, servo, hsv, base, amp, kx, ky):
    cmd_t, cmd_v, times, real = [], [], [], []
    ref = None
    t0 = time.time()
    last = None
    while True:
        frame = cam.read()
        now = time.time()
        t = now - t0
        b, _ = D.candidates(frame, hsv)
        if b:
            px = b[0]["x"] if axis == PAN else b[0]["y"]
            if ref is None:
                ref = px
            # pan+ moves the picture left, tilt+ moves it down
            off = -(px - ref) / kx if axis == PAN else (px - ref) / ky
            times.append(t)
            real.append(off)
        p = pattern(t, amp)
        if p is None:
            break
        if p != last:
            servo.set_us(axis, base[axis] + p)
            cmd_t.append(time.time() - t0)
            cmd_v.append(p)
            last = p
    servo.set_us(axis, base[axis])
    return cmd_t, cmd_v, times, real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=("pan", "tilt", "both"), default="both")
    ap.add_argument("--amp", type=float, default=60.0, help="µs, half the swing")
    ap.add_argument("--pan", type=float, default=1500)
    ap.add_argument("--tilt", type=float, default=1375)
    ap.add_argument("--hz", type=float, default=100)
    args = ap.parse_args()
    kx, ky = DEFAULTS["kx"], DEFAULTS["ky"]

    vcfg = D.load_config()
    laser.off()
    servo = PCA9685(freq=args.hz)
    base = [args.pan, args.tilt]
    servo.set_us(PAN, base[0])
    servo.set_us(TILT, base[1])
    cam = Camera()
    cam.lock(vcfg["camera"])
    time.sleep(0.8)
    res = {}
    try:
        for name, axis in (("pan", PAN), ("tilt", TILT)):
            if args.axis not in (name, "both"):
                continue
            for _ in range(10):
                cam.read()
            if not D.candidates(cam.read(), vcfg["hsv"])[0]:
                print("공이 화면에 안 보여요. 공을 화면 안에 두고 다시 실행하세요.")
                return
            cmd_t, cmd_v, times, real = run_axis(axis, cam, servo, vcfg["hsv"], base, args.amp, kx, ky)
            with open(f"/tmp/sysid_{name}.csv", "w") as f:
                f.write("kind,t,v\n")
                f.writelines(f"cmd,{a:.4f},{b:.2f}\n" for a, b in zip(cmd_t, cmd_v))
                f.writelines(f"real,{a:.4f},{b:.2f}\n" for a, b in zip(times, real))
            err, d, tau = fit(cmd_t, cmd_v, times, real)
            fps = len(times) / (times[-1] - times[0])
            gain = sum(abs(x) for x in real) / max(1e-6, sum(abs(x) for x in
                       simulate(cmd_t, cmd_v, times, d, tau)))
            res[name] = {"delay": d, "tau": tau, "rms": math.sqrt(err), "fps": fps, "frames": len(times),
                         "scale": gain}
            print(f"{name}: 지연 {d * 1000:.0f}ms, 반응시간(tau) {tau * 1000:.0f}ms, 맞춤 오차 {math.sqrt(err):.1f}µs, "
                  f"{fps:.1f}fps, 실제/명령 크기 {gain:.2f}", flush=True)
            time.sleep(0.5)
    finally:
        laser.off()
        servo.release(PAN)
        servo.release(TILT)
        servo.close()
        cam.close()
    if res:
        print(json.dumps(res))


if __name__ == "__main__":
    main()
