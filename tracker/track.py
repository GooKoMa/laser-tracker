"""Main tracking loop: camera -> detection -> Kalman + PID -> servos + laser.

Run on the Pi (stop tools/hsv_tuner.py first, it holds the camera):

    cd ~/laser-tracker && python3 -m tracker.track          # live view on :8081
    python3 -m tracker.track --no-laser                     # servos only
    python3 -m tracker.track --no-servo                     # watch only, nothing moves

Ctrl+C stops: laser off, servos released.
Optional overrides for control.DEFAULTS go in config/track.json.
Aim point (where the laser dot shows up) comes from config/laser.json
(tools/laser_calib.py) and is corrected while tracking: when the ball sits
still and the laser dot is seen next to it, the aim moves toward the dot.
"""
import argparse
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from . import aim as A
from . import detect as D
from . import laser
from .probe import Prober
from . import inject as INJ
from .camera import Camera
from .control import Tracker
from .servo import PCA9685

TRACK_CFG = os.path.join(os.path.dirname(__file__), "..", "config", "track.json")
PAN, TILT = 0, 1

view = {"jpeg": None, "status": {}, "frame": None, "commands": []}
view_lock = threading.Lock()

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>tracker</title>
<style>body{font-family:-apple-system,sans-serif;margin:16px}img{width:640px;image-rendering:pixelated}
#s{font-family:monospace;margin-top:8px}</style></head><body>
<h3>추적 화면</h3><div id="w" style="color:#fff;background:#c00;padding:6px;display:none"></div>
<img id="v" src="/stream">
<div style="margin-top:8px">레이저 조준 손보정(1px):
 <button onclick="nd(-1,0)">←</button><button onclick="nd(1,0)">→</button>
 <button onclick="nd(0,-1)">↑</button><button onclick="nd(0,1)">↓</button>
 <button onclick="cmd({reset_learned:1})">자동 보정값 초기화</button>
 <span style="color:#666">빨간 + = 조준점(레이저가 맞는 곳), 노란 원 = 찾은 레이저 점</span></div>
<div id="s"></div>
<script>let lastF=-1,lastT=Date.now();
function cmd(o){fetch('/aim',{method:'POST',body:JSON.stringify(o)})}
function nd(dx,dy){cmd({dx:dx,dy:dy})}
function warn(t){const w=document.getElementById('w');w.style.display=t?'block':'none';w.textContent=t}
async function p(){try{const j=await (await fetch('/status',{cache:'no-store'})).json();
 document.getElementById('s').textContent=JSON.stringify(j);
 if(j.frame!==lastF){lastF=j.frame;lastT=Date.now();warn('')}
 else if(Date.now()-lastT>1500)warn('카메라 프레임이 멈췄어요 (파이 프로그램 멈춤)')}
catch(e){warn('파이 연결 끊김 (랜선/전원 확인) - 다시 연결되면 새로고침');lastT=Date.now()}
 setTimeout(p,300)}p()</script></body></html>"""


class ViewHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE.encode())
        elif self.path == "/status":
            with view_lock:
                body = json.dumps(view["status"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/raw.jpg":  # last camera frame without drawings
            with view_lock:
                f = view["frame"]
            if f is None:
                self.send_error(503)
                return
            ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            self.wfile.write(jpg.tobytes())
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    with view_lock:
                        jpg = view["jpeg"]
                    if jpg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 15)
            except OSError:
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/aim":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError:
            self.send_error(400)
            return
        with view_lock:
            view["commands"].append(body)
        self.send_response(204)
        self.end_headers()


def draw(frame, trk, blobs, fps, aim_px=None, dot=None):
    img = frame.copy()
    for b in blobs:
        cv2.circle(img, (int(b["x"]), int(b["y"])), int(b["r"]), (128, 128, 128), 1)
    if trk.last:
        b = trk.last
        cv2.circle(img, (int(b["x"]), int(b["y"])), int(b["r"]), (0, 255, 0), 2)
    pp = trk.predicted_pixel()
    if pp and trk.state != "SEARCH":
        cv2.drawMarker(img, (int(pp[0]), int(pp[1])), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.drawMarker(img, (int(trk.c["cx"]), int(trk.c["cy"])), (255, 255, 255), cv2.MARKER_SQUARE, 8, 1)
    if aim_px:
        cv2.drawMarker(img, (int(round(aim_px[0])), int(round(aim_px[1]))), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
    if dot:
        cv2.circle(img, (int(round(dot[0])), int(round(dot[1]))), 6, (0, 255, 255), 1)
    color = {"TRACK": (0, 200, 0), "COAST": (0, 200, 255), "SEARCH": (0, 0, 255)}[trk.state]
    label = trk.state + (f"/{trk.searcher.phase}" if trk.state == "SEARCH" else "")
    cv2.putText(img, f"{label} {fps:4.1f}fps", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-laser", action="store_true")
    ap.add_argument("--no-servo", action="store_true")
    ap.add_argument("--port", type=int, default=8081, help="live view port (0 = off)")
    ap.add_argument("--log", help="write one CSV line per frame to this file (for tuning)")
    ap.add_argument("--servo-hz", type=float, default=100, help="PCA9685 pulse rate (backlash values in control.py were measured at 100)")
    ap.add_argument("--probe", type=float, default=0,
                    help="every N s while the ball is still: blink the laser off to measure where the dot lands (0 = off)")
    ap.add_argument("--probe-log", help="CSV file for the probe results")
    ap.add_argument("--aim-learn", action="store_true", help="correct the aim point from the probe results")
    ap.add_argument("--inject", choices=sorted(INJ.PATTERNS),
                    help="test: add a known virtual motion to a still ball (use --no-laser); stops when done")
    ap.add_argument("--params", help='JSON of tracker settings to override, e.g. \'{"kf_model": "ca"}\'')
    args = ap.parse_args()

    def _stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)  # kill -> same clean shutdown as Ctrl+C

    vcfg = D.load_config()
    hsv = vcfg["hsv"]
    tcfg = {"acquire_min_fill": hsv["min_fill"], "drive": not args.no_servo}
    if os.path.exists(TRACK_CFG):
        with open(TRACK_CFG) as f:
            tcfg.update(json.load(f))
    if args.params:
        tcfg.update(json.loads(args.params))
        print("params:", args.params, flush=True)
    trk = Tracker(tcfg)
    track_fill = trk.c["track_min_fill"]
    aimer = A.Aimer.load()
    if not aimer.calibrated:
        print("레이저 조준점 보정 없음 → 화면 중앙을 조준. tools/laser_calib.py 를 먼저 실행하세요.")
    # measure the aim only when things are calm: ball still and the laser on for a while
    CALM_HOLD_FRAMES, LASER_ON_S = 8, 0.3
    prober = Prober(every_s=args.probe) if args.probe > 0 else None
    probe_f = None
    if prober and args.probe_log:
        probe_f = open(args.probe_log, "w")
        probe_f.write("t,pan,tilt,bx,by,r,dx,dy,dist,peak,aim_x,aim_y\n")
    last_probe = None
    t_inject = None

    laser.off()
    servo = None if args.no_servo else PCA9685(freq=args.servo_hz)
    if servo:
        print(f"servo {args.servo_hz:.0f}Hz, step {servo.step_us:.2f}us", flush=True)
    if servo:
        servo.set_us(PAN, trk.pan)
        servo.set_us(TILT, trk.tilt)
        time.sleep(0.4)

    cam = Camera()
    if vcfg["camera"]:
        cam.lock(vcfg["camera"])
    else:
        cam.auto_then_lock()

    if args.port:
        srv = ThreadingHTTPServer(("0.0.0.0", args.port), ViewHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"live view: http://192.168.2.2:{args.port}")

    logf = None
    if args.log:
        logf = open(args.log, "w")
        logf.write("t,state,bx,by,seen_pan,seen_tilt,kf_pan,kf_tilt,vel_pan,vel_tilt,cmd_pan,cmd_tilt,out_pan,out_tilt,aim_x,aim_y,inj_pan,inj_tilt,inj_vpan,inj_vtilt\n")
    laser_on = False
    laser_since = 0.0
    hold_frames = 0
    last_save = 0.0
    dot = None
    sent = (trk.pan, trk.tilt)
    frame_no = 0
    t_prev = time.time()
    n, t_fps, fps = 0, t_prev, 0.0
    last_print = 0.0
    try:
        while True:
            frame = cam.read()
            now = time.time()
            dt = min(0.1, now - t_prev)
            t_prev = now

            with view_lock:
                cmds, view["commands"] = view["commands"], []
                view["frame"] = frame
            for cmd in cmds:  # buttons on the live page
                if cmd.get("reset_learned"):
                    aimer.reset_learned()
                aimer.nudge(float(cmd.get("dx", 0)), float(cmd.get("dy", 0)))

            aim_px = aimer.aim_at(trk.pan, trk.tilt, (trk.c["cx"], trk.c["cy"]))
            trk.c["aim_x"], trk.c["aim_y"] = aim_px
            blobs, _ = D.candidates(frame, hsv, min_fill=track_fill)
            inj = (0.0, 0.0, False)
            if args.inject:
                if t_inject is None:
                    t_inject = now
                fn = INJ.PATTERNS[args.inject]
                inj = fn(now - t_inject)
                if inj[2] is None:
                    print("inject finished", flush=True)
                    break
                kx, ky = trk.c["kx"], trk.c["ky"]
                blobs = [dict(b, x=b["x"] + inj[0] * kx, y=b["y"] - inj[1] * ky) for b in blobs]
                inj_v = INJ.velocity(fn, now - t_inject)
            pan, tilt, want_laser = trk.step(blobs, dt)
            out = tuple(trk.servo_out())  # what goes to the servos (+ backlash compensation)

            # aim check: ball still + laser on -> blink the laser to see where the dot lands
            hold_frames = hold_frames + 1 if trk.state == "TRACK" and all(trk.hold) else 0
            if dot and (not last_probe or now - last_probe["t"] > 1.0):
                dot = None  # show a measured dot for one second
            if prober:
                calm = hold_frames >= CALM_HOLD_FRAMES and trk.last is not None
                laser_ok = laser_on and now - laser_since >= LASER_ON_S
                res = prober.step(frame, now, calm, laser_ok, trk.last, (pan, tilt))
                if res:
                    last_probe = res
                    dot = (res["bx"] + res["dx"], res["by"] + res["dy"])
                    if probe_f:
                        probe_f.write(",".join(str(res[k]) for k in
                                               ("t", "pan", "tilt", "bx", "by", "r", "dx", "dy", "dist", "peak"))
                                      + f",{aim_px[0]:.2f},{aim_px[1]:.2f}\n")
                        probe_f.flush()
                    if args.aim_learn:
                        # move the aim point to where the dot really is (dot - aim), not by
                        # dot - ball: the ball may sit a pixel or two off the aim (hold slack)
                        # and that must not leak into the aim point
                        aimer.learn(pan, tilt, (res["bx"] + res["dx"] - aim_px[0], res["by"] + res["dy"] - aim_px[1]))
            if aimer.changed and now - last_save > 5.0:
                aimer.save()
                last_save = now
            if logf:
                b = trk.last
                kf = trk.kf
                logf.write(",".join(str(v) for v in (
                    round(now, 4), trk.state,
                    "" if not b else round(b["x"], 2), "" if not b else round(b["y"], 2),
                    round(trk.seen[0], 2), round(trk.seen[1], 2),
                    "" if not kf[0].ready else round(kf[0].pos, 2), "" if not kf[1].ready else round(kf[1].pos, 2),
                    "" if not kf[0].ready else round(kf[0].vel, 1), "" if not kf[1].ready else round(kf[1].vel, 1),
                    round(pan, 2), round(tilt, 2), round(out[0], 2), round(out[1], 2),
                    round(aim_px[0], 2), round(aim_px[1], 2),
                    round(inj[0], 2), round(inj[1], 2),
                    round(inj_v[0], 1) if args.inject else 0, round(inj_v[1], 1) if args.inject else 0)) + "\n")

            if servo and out != sent:
                servo.set_us(PAN, out[0])
                servo.set_us(TILT, out[1])
                sent = out
            want_laser = want_laser and not args.no_laser
            if prober and want_laser and prober.laser_override() is not None:
                want_laser = prober.laser_override()  # measurement blink
            if want_laser != laser_on:
                (laser.on if want_laser else laser.off)()
                laser_on = want_laser
                laser_since = now

            n += 1
            frame_no += 1
            if now - t_fps >= 1.0:
                fps, n, t_fps = n / (now - t_fps), 0, now
            if args.port and n % 2 == 0:  # encode every other frame to save CPU
                ok, jpg = cv2.imencode(".jpg", draw(frame, trk, blobs, fps, aim_px, dot), [cv2.IMWRITE_JPEG_QUALITY, 70])
                st = {"frame": frame_no, "state": trk.state, "fps": round(fps, 1), "pan": round(pan), "tilt": round(tilt),
                      "laser": laser_on,
                      "vel": [round(trk.kf[0].vel), round(trk.kf[1].vel)] if trk.kf[0].ready else None,
                      "ball": None if not trk.last else {
                          "r": round(trk.last["r"]), "fill": round(trk.last["fill"], 2),
                          "contrast": None if trk.last.get("contrast") is None else round(trk.last["contrast"], 2)},
                      "hold": trk.hold, "suspect_s": round(trk.suspect, 2),
                      "aim": [round(aim_px[0], 1), round(aim_px[1], 1)],
                      "dot": None if not dot else [round(dot[0], 1), round(dot[1], 1)],
                      "learned": aimer.n_learn, "manual": aimer.manual,
                      "probe": None if not last_probe else {
                          "n": len(prober.results), "dx": last_probe["dx"], "dy": last_probe["dy"]}}
                with view_lock:
                    view["jpeg"] = jpg.tobytes() if ok else view["jpeg"]
                    view["status"] = st
            if now - last_print > 1.0:
                last_print = now
                print(f"{trk.state:5s} {fps:4.1f}fps pan={pan:6.0f} tilt={tilt:6.0f} laser={int(laser_on)}",
                      flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if logf:
            logf.close()
        if probe_f:
            probe_f.close()
        laser.off()
        if aimer.changed:
            aimer.save()
        if servo:
            servo.release(PAN)
            servo.release(TILT)
            servo.close()
        cam.close()


if __name__ == "__main__":
    main()
