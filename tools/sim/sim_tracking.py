import sys, math, random
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..'))
from tracker.control import Tracker, LEGACY
random.seed(1)
def run(name, path, T=4.0, occl=None, delay_frames=2, tau=0.07):
    trk = Tracker(LEGACY); dt = 1/30
    pan, tilt = 1500.0, 1500.0          # actual servo angles
    cmd_hist = [(1500.0,1500.0)]*(delay_frames+1)
    errs=[]; states={}; t=0.0
    while t < T:
        bx, by = path(t)                 # ball world direction (µs units)
        cp, ct = cmd_hist[-1-delay_frames]
        a = dt/(tau+dt); pan += a*(cp-pan); tilt += a*(ct-tilt)
        px = 160 + (bx-pan)*trk.c['kx'] + random.gauss(0,1); py = 120 - (by-tilt)*trk.c['ky'] + random.gauss(0,1)
        visible = 0<=px<320 and 0<=py<240 and not (occl and occl[0]<=t<occl[1])
        blobs = [{"x":px,"y":py,"r":15,"area":700,"fill":0.8}] if visible else []
        # need trk to know actual-ish angles: it uses its own command; fine
        p, ti, las = trk.step(blobs, dt)
        cmd_hist.append((p, ti))
        states[trk.state]=states.get(trk.state,0)+1
        if t>1.0: errs.append(math.hypot(bx-pan, by-tilt))
        t+=dt
    rms=math.sqrt(sum(e*e for e in errs)/len(errs))
    print(f"{name:28s} rms={rms:6.1f}us max={max(errs):6.1f}us states={states}")
run("still ball", lambda t:(1580,1450))
run("slow line 150us/s", lambda t:(1400+150*t,1450))
run("fast line 400us/s", lambda t:(1300+400*t,1450), T=1.4)
run("circle r120 0.5Hz", lambda t:(1500+120*math.cos(math.pi*t),1450+120*math.sin(math.pi*t)))
run("slow+occlusion 0.3s", lambda t:(1400+150*t,1450), occl=(2.0,2.3))
run("slow+occlusion 0.6s", lambda t:(1400+150*t,1450), occl=(2.0,2.6))
