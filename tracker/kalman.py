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

    def vel_ahead(self, t):
        return float(self.x[1])


class KalmanCA:
    """Like Kalman1D but also estimates acceleration, so a ball going round a
    curve is predicted to keep turning (a straight-line prediction aims at the
    outside of the curve, more so the further ahead it looks).
    The acceleration fades towards 0 with time constant acc_tau (Singer model)
    so a ball that stops turning is not predicted to keep curving."""

    def __init__(self, jerk_std=20000.0, meas_std=3.0, acc_tau=0.5):
        self.jerk_var = jerk_std ** 2
        self.R = meas_std ** 2
        self.acc_tau = acc_tau
        self.x = None   # [pos, vel, acc]
        self.P = None

    @property
    def ready(self):
        return self.x is not None

    def reset(self, pos):
        self.x = np.array([pos, 0.0, 0.0])
        self.P = np.diag([self.R, 300.0 ** 2, 3000.0 ** 2])

    def predict(self, dt):
        if self.x is None:
            return
        f = np.exp(-dt / self.acc_tau) if self.acc_tau > 0 else 1.0
        F = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, f]])
        G = np.array([dt ** 3 / 6, dt ** 2 / 2, dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.jerk_var * np.outer(G, G)

    def update(self, z):
        if self.x is None:
            self.reset(z)
            return
        S = self.P[0, 0] + self.R
        K = self.P[:, 0] / S
        self.x = self.x + K * (z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])

    def inflate(self, pos_std, vel_std):
        if self.x is None:
            return
        self.P = self.P + np.diag([pos_std ** 2, vel_std ** 2, (vel_std * 10) ** 2])
        self.x[2] = 0.0   # a bounce is not a curve

    def gate(self, n_std=4.0):
        return n_std * float(np.sqrt(self.P[0, 0] + self.R))

    @property
    def pos(self):
        return float(self.x[0])

    @property
    def vel(self):
        return float(self.x[1])

    @property
    def acc(self):
        return float(self.x[2])

    def _fade(self, t):
        # integral of the fading acceleration: a·tau·(1 - e^(-t/tau)) for speed,
        # and a·tau·(t - tau·(1 - e^(-t/tau))) for position
        tau = self.acc_tau
        if tau <= 0:
            return t, t * t / 2
        e = 1 - np.exp(-t / tau)
        return tau * e, tau * (t - tau * e)

    def ahead(self, t):
        dv, dp = self._fade(t)
        return float(self.x[0] + self.x[1] * t + self.x[2] * dp)

    def vel_ahead(self, t):
        dv, _ = self._fade(t)
        return float(self.x[1] + self.x[2] * dv)
