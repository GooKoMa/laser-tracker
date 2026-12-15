"""Run the tracker while the MB102 power switch is on.

The MB102 only powers the servos; the Pi has its own supply, so the Pi needs a
wire to know the switch state:

    MB102 right-side jumper on 3.3V  ->  that side's + rail  ->  220Ω  ->  T-Cobbler P17 (GPIO17)

(GND is already shared through the PCA9685.) NEVER use the 5V side for this
wire: 5V on a GPIO pin can damage the Pi.

    switch ON  -> starts `python3 -m tracker.track` (laser on while tracking)
    switch OFF -> stops it (laser off, servos released)
    tracker crashes while ON -> restarted after a short wait

Start by hand:   cd ~/laser-tracker && python3 tools/switch_runner.py [tracker args...]
Start at boot:   bash tools/install_autostart.sh
Log:             /tmp/switch_runner.log (runner), /tmp/track.log (tracker)
"""
import os
import signal
import subprocess
import sys
import time

PIN = 17
REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOG = "/tmp/switch_runner.log"
TRACK_LOG = "/tmp/track.log"
DEBOUNCE_S = 0.5     # the switch must stay in a new position this long
POLL_S = 0.1


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def setup_pin():
    # input with pull-down: no wire / switch off reads low
    subprocess.run(["pinctrl", "set", str(PIN), "ip", "pd"], check=True)


def switch_on():
    out = subprocess.run(["pinctrl", "get", str(PIN)], capture_output=True, text=True).stdout
    return "| hi" in out


def tracker_running_elsewhere():
    r = subprocess.run(["pgrep", "-f", "^python3 -m tracker.track"], capture_output=True, text=True)
    return r.stdout.strip() != ""


def start(extra):
    if tracker_running_elsewhere():
        log("다른 추적 프로그램이 이미 실행 중 → 새로 시작하지 않음 (카메라는 하나만 쓸 수 있음)")
        return None
    f = open(TRACK_LOG, "w")
    p = subprocess.Popen(["python3", "-m", "tracker.track", *extra], cwd=REPO,
                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    log(f"스위치 ON → 추적 시작 (pid {p.pid})")
    return p


def stop(p, why):
    if p is None or p.poll() is not None:
        return
    log(f"{why} → 추적 정지 (pid {p.pid})")
    p.send_signal(signal.SIGTERM)  # tracker turns the laser off and releases the servos
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        subprocess.run(["pinctrl", "set", "23", "op", "dl"])  # make sure the laser is off


def main():
    extra = sys.argv[1:]
    setup_pin()
    log(f"스위치 감시 시작 (GPIO{PIN}), 추적 옵션: {extra or '없음'}")
    proc = None
    state = switch_on()
    changed_at = time.time()
    raw_prev = state
    next_try = 0.0
    if state:
        proc = start(extra)

    def _quit(*_):
        stop(proc, "감시 프로그램 종료")
        sys.exit(0)
    signal.signal(signal.SIGTERM, _quit)
    signal.signal(signal.SIGINT, _quit)

    while True:
        raw = switch_on()
        now = time.time()
        if raw != raw_prev:
            raw_prev, changed_at = raw, now
        if raw != state and now - changed_at >= DEBOUNCE_S:
            state = raw
            if state:
                proc = start(extra)
            else:
                stop(proc, "스위치 OFF")
                proc = None
        if state and (proc is None or proc.poll() is not None) and now >= next_try:
            if proc is not None:
                log(f"추적 프로그램이 스스로 꺼짐 (코드 {proc.returncode}) → 3초 뒤 다시 시작")
                proc = None
                next_try = now + 3
                continue
            proc = start(extra)
            if proc is None:
                next_try = now + 5
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
