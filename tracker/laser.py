"""KY-008 laser on GPIO23 via the MPS2222A transistor (high = on)."""
import atexit
import subprocess

PIN = 23


def _set(level):
    subprocess.run(["pinctrl", "set", str(PIN), "op", level], check=True)


def on():
    _set("dh")


def off():
    _set("dl")


atexit.register(off)  # never leave the laser on when a script exits
