"""Web tool for tuning the ball colour range. Run on the Pi, open from the Mac:

    cd ~/laser-tracker && python3 tools/hsv_tuner.py
    -> http://192.168.2.2:8080

Click the ball in the left picture to auto-measure its colour, optionally
measure again with the laser on, fine-tune with the sliders, then press Save
(writes config/vision.json, also the locked camera values).
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tracker import detect as D  # noqa: E402
from tracker import laser  # noqa: E402
from tracker.camera import Camera  # noqa: E402

PORT = 8080
LASER_MAX_S = 5.0  # manual laser toggle switches itself off after this

state_lock = threading.Lock()
cam_lock = threading.Lock()
cfg = D.load_config()
hsv_p = cfg["hsv"]
latest = {"frame": None, "jpeg": None, "ball": None, "fps": 0.0, "seq": 0}
samples = []          # measure_ball() results that make up the current auto range
last_click = None     # (x, y) of the last click, reused for the laser-on measurement
laser_until = 0.0
cam = None


def capture_loop():
    global laser_until
    n, t0 = 0, time.time()
    while True:
        with cam_lock:
            frame = cam.read()
        with state_lock:
            p = dict(hsv_p)
        ball, mask = D.detect(frame, p)

        view = frame.copy()
        if ball:
            c = (int(ball["x"]), int(ball["y"]))
            cv2.circle(view, c, int(ball["r"]), (0, 255, 0), 2)
            cv2.drawMarker(view, c, (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        if last_click:
            cv2.drawMarker(view, last_click, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
        both = np.hstack([view, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        ok, jpg = cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 70])

        n += 1
        now = time.time()
        if laser_until and now > laser_until:
            laser.off()
            laser_until = 0.0
        with state_lock:
            latest.update(frame=frame, jpeg=jpg.tobytes() if ok else latest["jpeg"], ball=ball,
                          seq=latest["seq"] + 1)
            if now - t0 >= 1.0:
                latest["fps"] = n / (now - t0)
                n, t0 = 0, now


def frame_after(seq, timeout=1.0):
    t_end = time.time() + timeout
    while time.time() < t_end:
        with state_lock:
            if latest["seq"] > seq:
                return latest["frame"]
        time.sleep(0.01)
    return latest["frame"]


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>공 색 맞추기</title>
<style>
body{font-family:-apple-system,sans-serif;margin:16px;max-width:980px}
#v{width:100%;image-rendering:pixelated;cursor:crosshair;border:1px solid #888}
.row{display:flex;align-items:center;gap:8px;margin:4px 0}
.row label{width:130px}.row input{flex:1}.row span{width:44px;text-align:right}
button{font-size:15px;padding:8px 12px;margin:4px 4px 4px 0}
#st{font-family:monospace;background:#f3f3f3;padding:8px;margin:8px 0}
.hint{color:#555;font-size:14px}
</style></head><body>
<h2>공 색 맞추기</h2>
<p class="hint">왼쪽: 카메라 화면(초록 원 = 찾은 공) · 오른쪽: 공 색으로 인식된 부분(흰색).<br>
1) 왼쪽 화면에서 <b>공을 클릭</b> → 색 자동 측정 (공을 옮겨 가며 여러 번 클릭하면 합쳐져요) &nbsp; 2) (선택) <b>레이저 켜고 측정</b> &nbsp; 3) 슬라이더로 다듬기 &nbsp; 4) <b>저장</b></p>
<img id="v" src="/stream">
<div id="st">...</div>
<div>
<button onclick="post('/api/laser_measure')">레이저 켜고 측정</button>
<button onclick="post('/api/reset_samples')">측정 초기화</button>
<button onclick="post('/api/laser_toggle')">레이저 5초 켜기/끄기</button>
<button onclick="post('/api/recalibrate')">카메라 밝기 다시 맞추기</button>
<button onclick="post('/api/save')" style="font-weight:bold">저장</button>
</div>
<div id="sl"></div>
<h3>카메라 (빠른 공이 번지면 노출을 줄이고 게인을 올리기)</h3>
<div class="row"><label>노출 시간 (µs)</label><input type="range" id="exp" min="500" max="20000" step="100"
 oninput="document.getElementById('exp_v').textContent=this.value;sendCam()"><span id="exp_v"></span></div>
<div class="row"><label>게인 (밝기 증폭)</label><input type="range" id="gain" min="1" max="16" step="0.1"
 oninput="document.getElementById('gain_v').textContent=this.value;sendCam()"><span id="gain_v"></span></div>
<script>
const KEYS=[["h_lo","색상 시작 (H)",0,179,1],["h_hi","색상 끝 (H)",0,179,1],
["s_lo","선명도 최소 (S)",0,255,1],["s_hi","선명도 최대 (S)",0,255,1],
["v_lo","밝기 최소 (V)",0,255,1],["v_hi","밝기 최대 (V)",0,255,1],
["min_area","최소 크기 (px)",5,2000,5],["min_fill","최소 동그란 정도",0,1,0.05]];
let P={};
function wrapWarn(){const w=document.getElementById('ww');if(w)w.textContent=P.h_lo>P.h_hi?
 '⚠ 색상 시작 > 색상 끝: 빨강을 넘어 감싸는 범위예요(분홍·보라까지 포함될 수 있음)':''}
function render(){const d=document.getElementById('sl');d.innerHTML='<div id="ww" style="color:#c00"></div>';
 for(const [k,n,a,b,s] of KEYS){d.insertAdjacentHTML('beforeend',
 `<div class="row"><label>${n}</label><input type="range" id="${k}" min="${a}" max="${b}" step="${s}" value="${P[k]}"
 oninput="P['${k}']=+this.value;document.getElementById('${k}_v').textContent=this.value;wrapWarn();send()"><span id="${k}_v">${P[k]}</span></div>`)}wrapWarn()}
let tm=null;function send(){clearTimeout(tm);tm=setTimeout(()=>fetch('/api/config',{method:'POST',body:JSON.stringify(P)}),80)}
async function post(u,q=''){const r=await fetch(u+q,{method:'POST'});const j=await r.json();if(j.hsv){P=j.hsv;render()}if(j.msg)msg=j.msg}
let msg='';
document.getElementById('v').onclick=e=>{const im=e.target,r=im.getBoundingClientRect();
 const x=Math.round((e.clientX-r.left)/r.width*im.naturalWidth),y=Math.round((e.clientY-r.top)/r.height*im.naturalHeight);
 if(x>=im.naturalWidth/2){msg='왼쪽 카메라 화면의 공을 클릭하세요';return}
 post('/api/click',`?x=${x}&y=${y}`)};
async function poll(){try{const j=await (await fetch('/api/status')).json();
 const b=j.ball?`공 x=${j.ball.x.toFixed(0)} y=${j.ball.y.toFixed(0)} 반지름=${j.ball.r.toFixed(0)} 동그란정도=${j.ball.fill.toFixed(2)}`:'공 못 찾음';
 document.getElementById('st').textContent=`${j.fps.toFixed(1)} fps | ${b} | 레이저 ${j.laser?'켜짐':'꺼짐'} | 측정 ${j.samples}개 ${msg?'| '+msg:''}`}catch(e){}
 setTimeout(poll,300)}
let tc=null;function sendCam(){clearTimeout(tc);tc=setTimeout(()=>fetch('/api/camera',{method:'POST',
 body:JSON.stringify({ExposureTime:+document.getElementById('exp').value,AnalogueGain:+document.getElementById('gain').value})}),150)}
function loadCam(){fetch('/api/camera').then(r=>r.json()).then(c=>{if(!c)return;
 for(const [id,k] of [['exp','ExposureTime'],['gain','AnalogueGain']]){const v=Math.round(c[k]*10)/10;
 document.getElementById(id).value=v;document.getElementById(id+'_v').textContent=v}})}
fetch('/api/config').then(r=>r.json()).then(j=>{P=j;render()});loadCam();poll();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                while True:
                    with state_lock:
                        jpg = latest["jpeg"]
                    if jpg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif path == "/api/config":
            with state_lock:
                self._json(hsv_p)
        elif path == "/api/camera":
            self._json(cam.locked)
        elif path == "/api/status":
            with state_lock:
                self._json({"fps": latest["fps"], "ball": latest["ball"],
                            "laser": bool(laser_until), "samples": len(samples)})
        else:
            self.send_error(404)

    def _apply_samples(self, head):
        with state_lock:
            hsv_p.update(D.thresholds_from(samples, hsv_p))
            s_ball = min(m["s_ball"] for m in samples)
            s_bg = max(m["s_bg"] for m in samples)
            gap = s_ball - s_bg
            note = (f"공 선명도 ≥{s_ball}, 배경(같은 색상) ≤{s_bg} → 기준 {hsv_p['s_lo']} (여유 {gap})"
                    if gap > 0 else f"주의: 배경 선명도({s_bg})가 공({s_ball})과 겹쳐요")
            self._json({"hsv": hsv_p, "msg": f"{head}: {note}"})

    def do_POST(self):
        global last_click, laser_until
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/api/config":
            n = int(self.headers.get("Content-Length", 0))
            new = json.loads(self.rfile.read(n) or b"{}")
            with state_lock:
                for k in D.DEFAULT_HSV:
                    if k in new:
                        hsv_p[k] = float(new[k]) if k == "min_fill" else int(new[k])
            self._json({"ok": True})
        elif u.path == "/api/camera":
            n = int(self.headers.get("Content-Length", 0))
            new = json.loads(self.rfile.read(n) or b"{}")
            vals = dict(cam.locked)
            vals["ExposureTime"] = max(100, min(30000, int(new.get("ExposureTime", vals["ExposureTime"]))))
            vals["AnalogueGain"] = max(1.0, min(16.0, float(new.get("AnalogueGain", vals["AnalogueGain"]))))
            with cam_lock:
                cam.lock(vals)
            self._json({"ok": True})
        elif u.path == "/api/click":
            x, y = int(q["x"]), int(q["y"])
            with state_lock:
                frame = latest["frame"]
            m = D.measure_ball(frame, x, y)
            if m is None:
                self._json({"msg": "거기는 공 색이 아니에요. 공 위를 클릭하세요"})
                return
            last_click = (x, y)
            samples.append(m)
            self._apply_samples(f"측정 {len(samples)}개 반영")
        elif u.path == "/api/laser_measure":
            if not last_click:
                self._json({"msg": "먼저 공을 클릭하세요"})
                return
            laser.on()
            try:
                time.sleep(0.3)
                with state_lock:
                    seq = latest["seq"]
                frame = frame_after(seq + 2)
            finally:
                if not laser_until:
                    laser.off()
            m = D.measure_ball(frame, *last_click)
            if m is None:
                self._json({"msg": "레이저 켠 상태에서 공을 못 찾았어요"})
                return
            samples.append(m)
            self._apply_samples("레이저 켠 색도 포함")
        elif u.path == "/api/reset_samples":
            samples.clear()
            last_click = None
            self._json({"msg": "측정 초기화"})
        elif u.path == "/api/laser_toggle":
            if laser_until:
                laser.off()
                laser_until = 0.0
            else:
                laser.on()
                laser_until = time.time() + LASER_MAX_S
            self._json({"msg": "레이저 " + ("켬(5초)" if laser_until else "끔")})
        elif u.path == "/api/recalibrate":
            with cam_lock:
                vals = cam.auto_then_lock()
            cfg["camera"] = vals
            self._json({"msg": f"카메라 고정: 노출 {vals['ExposureTime']}us, 게인 {vals['AnalogueGain']:.2f}"})
        elif u.path == "/api/save":
            with state_lock:
                cfg["hsv"] = dict(hsv_p)
            cfg["camera"] = cam.locked
            D.save_config(cfg)
            self._json({"msg": "저장됨 (config/vision.json)"})
        else:
            self.send_error(404)


def main():
    global cam
    laser.off()
    cam = Camera()
    if cfg["camera"]:
        cam.lock(cfg["camera"])
        print("camera locked to saved values:", cfg["camera"])
    else:
        print("camera locked:", cam.auto_then_lock())
    threading.Thread(target=capture_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"open http://192.168.2.2:{PORT}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        laser.off()
        cam.close()


if __name__ == "__main__":
    main()
