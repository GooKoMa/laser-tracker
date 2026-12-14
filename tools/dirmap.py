import time, cv2, numpy as np
from smbus2 import SMBus
from picamera2 import Picamera2
A=0x40
def setp(b,ch,us):
    r=0x06+4*ch
    if us is None: b.write_i2c_block_data(A,r,[0,0,0,0x10]); return
    us=max(1000,min(2000,us)); t=int(round(us*4096/20000)); b.write_i2c_block_data(A,r,[0,0,t&0xFF,t>>8])
cam=Picamera2(); cam.configure(cam.create_video_configuration(main={"size":(320,240),"format":"RGB888"})); cam.start(); time.sleep(1.5)
def grab(name):
    time.sleep(0.6); [cam.capture_array() for _ in range(3)]; f=cam.capture_array(); cv2.imwrite(f"/tmp/{name}.jpg",f)
    return np.float32(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY))
with SMBus(1) as b:
    if b.read_byte_data(A,0xFE)!=121:
        b.write_byte_data(A,0x00,0x10); b.write_byte_data(A,0xFE,121)
    b.write_byte_data(A,0x00,0x20); time.sleep(0.01)
    setp(b,0,1500); setp(b,1,1500); g0=grab("dm_center")
    setp(b,0,1610); g1=grab("dm_pan_plus"); setp(b,0,1500); time.sleep(0.5)
    setp(b,1,1610); g2=grab("dm_tilt_plus"); setp(b,1,1500); time.sleep(0.5)
    setp(b,0,None); setp(b,1,None)
cam.stop()
win=cv2.createHanningWindow((320,240),cv2.CV_32F)
for n,g in (("pan +10deg",g1),("tilt +10deg",g2)):
    (dx,dy),resp=cv2.phaseCorrelate(g0,g,win)
    print(f"{n}: image shift dx={dx:+.1f}px dy={dy:+.1f}px (confidence {resp:.2f})")
