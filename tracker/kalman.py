"""Constant-velocity Kalman filter, one per axis.

State = [position, velocity]. Positions are in servo-pulse units (µs) so the
estimate does not depend on where the camera is pointing: a ball standing
still keeps the same value while the pan-tilt moves.
"""
import numpy as np


class Kalman1D:
    def __init__(self, accel_std=400.0, meas_std=3.0):
        self.accel_var = accel_std ** 2   # how fast the ball's speed may change (µs/s²)
        self.R = meas_std ** 2            # detection noise (µs)
        self.x = None                     # [pos, vel]
        self.P = None

    @property
    def ready(self):
        return self.x is not None

    def reset(self, pos):
        self.x = np.array([pos, 0.0])
        self.P = np.diag([self.R, 300.0 ** 2])  # speed unknown at first

    def predict(self, dt):
        if self.x is None:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.accel_var
        Q = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        if self.x is None:
            self.reset(z)
            return
        S = self.P[0, 0] + self.R
        K = self.P[:, 0] / S
        y = z - self.x[0]
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, self.P[0, :])

    def inflate(self, pos_std, vel_std):
        """Sudden change (bounce): trust the old estimate less so the next
        measurements quickly pull position and speed to the new motion."""
        if self.x is None:
            return
        self.P = self.P + np.diag([pos_std ** 2, vel_std ** 2])

    def gate(self, n_std=4.0):
        """Radius (µs) inside which a new detection is believable."""
        return n_std * float(np.sqrt(self.P[0, 0] + self.R))

    @property
    def pos(self):
        return float(self.x[0])

    @property
    def vel(self):
        return float(self.x[1])

    def ahead(self, t):
        """Predicted position t seconds from now (for latency compensation)."""
        return float(self.x[0] + self.x[1] * t)
