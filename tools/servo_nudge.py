# usage: python3 servo_nudge.py <channel> <pulse_us> [<pulse_us> ...]   ("off" = release)
import sys, time
from smbus2 import SMBus
ADDR=0x40
def us_to_ticks(us): return int(round(us*4096/20000))   # 50Hz -> 20ms period
with SMBus(1) as b:
    mode1=b.read_byte_data(ADDR,0x00)
    if b.read_byte_data(ADDR,0xFE)!=121:                 # prescale for 50Hz
        b.write_byte_data(ADDR,0x00,(mode1&0x7F)|0x10)   # sleep to change prescale
        b.write_byte_data(ADDR,0xFE,121)
    b.write_byte_data(ADDR,0x00,0x20)                    # wake, auto-increment
    time.sleep(0.005)
    ch=int(sys.argv[1]); reg=0x06+4*ch
    for p in sys.argv[2:]:
        if p=="off":
            b.write_i2c_block_data(ADDR,reg,[0,0,0,0x10]); print(f"ch{ch} off")
        else:
            us=max(1000,min(2000,int(p)))                 # safety clamp
            t=us_to_ticks(us); b.write_i2c_block_data(ADDR,reg,[0,0,t&0xFF,t>>8]); print(f"ch{ch} -> {us}us")
        time.sleep(0.8)
