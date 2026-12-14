"""PCA9685 servo driver over I2C (smbus2). ch0 = pan, ch1 = tilt.

The pulse is set in 4096 steps of one PWM period: at 50 Hz one step is
4.88 µs (≈0.44° on an MG90S), at 100 Hz 2.44 µs. A higher rate also makes
an analog servo push harder on small errors (it gets a pulse more often).
"""
import time

from smbus2 import SMBus

ADDR = 0x40
OSC = 25_000_000  # PCA9685 internal oscillator (Hz)


def prescale_for(freq):
    return int(round(OSC / (4096 * freq))) - 1  # 50 Hz -> 121, 100 Hz -> 60


class PCA9685:
    def __init__(self, bus=1, addr=ADDR, freq=50):
        self.addr = addr
        self.bus = SMBus(bus)
        pre = prescale_for(freq)
        self.period_us = 1e6 * (pre + 1) * 4096 / OSC  # actual period from the prescale
        if self.bus.read_byte_data(addr, 0xFE) != pre:
            mode1 = self.bus.read_byte_data(addr, 0x00)
            self.bus.write_byte_data(addr, 0x00, (mode1 & 0x7F) | 0x10)  # sleep to change prescale
            self.bus.write_byte_data(addr, 0xFE, pre)
        self.bus.write_byte_data(addr, 0x00, 0x20)  # wake, auto-increment
        time.sleep(0.005)

    @property
    def step_us(self):
        return self.period_us / 4096

    def us_to_ticks(self, us):
        return int(round(us * 4096 / self.period_us))

    def set_us(self, ch, us):
        t = self.us_to_ticks(us)
        self.bus.write_i2c_block_data(self.addr, 0x06 + 4 * ch, [0, 0, t & 0xFF, t >> 8])

    def release(self, ch):
        self.bus.write_i2c_block_data(self.addr, 0x06 + 4 * ch, [0, 0, 0, 0x10])  # full off

    def close(self):
        self.bus.close()
