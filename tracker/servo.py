"""PCA9685 servo driver over I2C (smbus2). ch0 = pan, ch1 = tilt."""
import time

from smbus2 import SMBus

ADDR = 0x40
PRESCALE_50HZ = 121  # 25MHz / (4096 * 50Hz) - 1


def us_to_ticks(us):
    return int(round(us * 4096 / 20000))


class PCA9685:
    def __init__(self, bus=1, addr=ADDR):
        self.addr = addr
        self.bus = SMBus(bus)
        if self.bus.read_byte_data(addr, 0xFE) != PRESCALE_50HZ:
            mode1 = self.bus.read_byte_data(addr, 0x00)
            self.bus.write_byte_data(addr, 0x00, (mode1 & 0x7F) | 0x10)  # sleep to change prescale
            self.bus.write_byte_data(addr, 0xFE, PRESCALE_50HZ)
        self.bus.write_byte_data(addr, 0x00, 0x20)  # wake, auto-increment
        time.sleep(0.005)

    def set_us(self, ch, us):
        t = us_to_ticks(us)
        self.bus.write_i2c_block_data(self.addr, 0x06 + 4 * ch, [0, 0, t & 0xFF, t >> 8])

    def release(self, ch):
        self.bus.write_i2c_block_data(self.addr, 0x06 + 4 * ch, [0, 0, 0, 0x10])  # full off

    def close(self):
        self.bus.close()
