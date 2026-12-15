import sys, math, random
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', '..'))
from tracker.control import Tracker, LEGACY
def run(name, ball, hidden, T=30.0, verbose=False):
    random.seed(2); trk=Tracker(LEGACY); dt=1/30; pan=tilt=1500.0; hist=[(1500.0,1500.0)]*3; t=0
    log=[]; prev=None; views=0; first_hide=None; found=None; laser_on_search=0
    while t<T:
        bx,by=ball(t); cp,ct=hist[-3]; a=dt/(0.07+dt); pan+=a*(cp-pan); tilt+=a*(ct-tilt)
        px=160+(bx-pan)*trk.c['kx']+random.gauss(0,1); py=120-(by-tilt)*trk.c['ky']+random.gauss(0,1)
        vis=0<=px<320 and 0<=py<240 and not hidden(t)
        p,ti,las=trk.step([{"x":px,"y":py,"r":15,"area":700,"fill":0.8}] if vis else [],dt); hist.append((p,ti))
        if trk.state=="SEARCH" and las: laser_on_search+=1
        if trk.state!=prev:
            log.append(f"{t:5.2f}s {trk.state}" + (f" seed=({trk.searcher.seed[0]:.0f},{trk.searcher.seed[1]:.0f})" if trk.state=="SEARCH" else ""))
            if trk.state=="SEARCH" and first_hide is None and t>0.5: first_hide=t
            if trk.state=="TRACK" and first_hide is not None and found is None: found=t
            prev=trk.state
        t+=dt
    print(f"== {name}: lost at {first_hide}, found at {found}, views_checked={trk.searcher.looks}, laser-on-while-searching={laser_on_search}")
    for l in log[:8]: print("   ",l)
# 1) rolls right-up at 250us/s, hidden from t=2 to 3.5s (keeps rolling, slowing)
def roll(t): 
    v=250; x=1450+v*min(t,4)-0*t; return (min(1950,x), min(1600,1400+80*min(t,4)))
run("hidden while rolling", roll, lambda t:2.0<=t<3.5)
# 2) picked up at t=2 and placed far away (pan 1050, tilt 1150) at t=2.5
run("moved to far corner", lambda t:(1550,1450) if t<2 else (1050,1150), lambda t:2.0<=t<2.5)
# 3) gone forever
run("gone", lambda t:(1550,1450), lambda t:t>=2.0, T=25)
