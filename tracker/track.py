"""Main tracking loop: camera -> detection -> Kalman + PID -> servos + laser.

Run on the Pi (stop tools/hsv_tuner.py first, it holds the camera):

    cd ~/laser-tracker && python3 -m tracker.track          # live view on :8081
    python3 -m tracker.track --no-laser                     # servos only
    python3 -m tracker.track --no-servo                     # watch only, nothing moves

Ctrl+C stops: laser off, servos released.
Optional overrides for control.DEFAULTS go in config/track.json.
"""
import argparse
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from . import detect as D
from . import laser
from .camera import Camera
from .control import Tracker
from .servo import PCA9685

TRACK_CFG = os.path.join(os.path.dirname(__file__), "..", "config", "track.json")
PAN, TILT = 0, 1

view = {"jpeg": None, "status": {}}
view_lock = threading.Lock()

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>tracker</title>
<style>body{font-family:-apple-system,sans-serif;margin:16px}img{width:640px;image-rendering:pixelated}
#s{font-family:monospace;margin-top:8px}</style></head><body>
<h3>추적 화면</h3><div id="w" style="color:#fff;background:#c00;padding:6px;display:none"></div>
<img id="v" src="/stream"><div id="s"></div>
<script>let lastF=-1,lastT=Date.now();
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


def draw(frame, trk, blobs, fps):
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
    color = {"TRACK": (0, 200, 0), "COAST": (0, 200, 255), "SEARCH": (0, 0, 255)}[trk.state]
    label = trk.state + (f"/{trk.searcher.phase}" if trk.state == "SEARCH" else "")
    cv2.putText(img, f"{label} {fps:4.1f}fps", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-laser", action="store_true")
    ap.add_argument("--no-servo", action="store_true")
    ap.add_argument("--port", type=int, default=8081, help="live view port (0 = off)")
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
    trk = Tracker(tcfg)
    track_fill = trk.c["track_min_fill"]

    laser.off()
    servo = None if args.no_servo else PCA9685()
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

    laser_on = False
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

            blobs, _ = D.candidates(frame, hsv, min_fill=track_fill)
            pan, tilt, want_laser = trk.step(blobs, dt)

            if servo and (pan, tilt) != sent:
                servo.set_us(PAN, pan)
                servo.set_us(TILT, tilt)
                sent = (pan, tilt)
            want_laser = want_laser and not args.no_laser
            if want_laser != laser_on:
                (laser.on if want_laser else laser.off)()
                laser_on = want_laser

            n += 1
            frame_no += 1
            if now - t_fps >= 1.0:
                fps, n, t_fps = n / (now - t_fps), 0, now
            if args.port and n % 2 == 0:  # encode every other frame to save CPU
                ok, jpg = cv2.imencode(".jpg", draw(frame, trk, blobs, fps), [cv2.IMWRITE_JPEG_QUALITY, 70])
                st = {"frame": frame_no, "state": trk.state, "fps": round(fps, 1), "pan": round(pan), "tilt": round(tilt),
                      "laser": laser_on,
                      "vel": [round(trk.kf[0].vel), round(trk.kf[1].vel)] if trk.kf[0].ready else None,
                      "ball": None if not trk.last else {
                          "r": round(trk.last["r"]), "fill": round(trk.last["fill"], 2),
                          "contrast": None if trk.last.get("contrast") is None else round(trk.last["contrast"], 2)},
                      "suspect_s": round(trk.suspect, 2)}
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
        laser.off()
        if servo:
            servo.release(PAN)
            servo.release(TILT)
            servo.close()
        cam.close()


if __name__ == "__main__":
    main()
