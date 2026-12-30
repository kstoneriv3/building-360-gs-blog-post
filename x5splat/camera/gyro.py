"""Gyro and gravity in the panorama's body frame, on the frame clock.

A static world direction d seen from the body obeys d' = -omega x d.
between(t0, t1) returns R with d(t1) = R d(t0).
"""

import numpy as np
from scipy.spatial.transform import Rotation


class Gyro:
    def __init__(self, imu, axes, shift=0.0, bias=None, gain=1.0):
        """imu rows: seconds, acc g x3, gyro deg/s x3. shift is added to frame times.
        axes maps sensor vectors to body vectors."""
        self.t = imu[:, 0]
        self.axes, self.shift = np.asarray(axes, float), shift
        self.w = np.deg2rad(imu[:, 4:7]) @ self.axes.T * gain - (0 if bias is None else np.asarray(bias))
        self.acc = imu[:, 1:4] @ self.axes.T
        d = (self.w[1:] + self.w[:-1]) / 2 * np.diff(self.t)[:, None]
        self.cum = np.vstack([np.zeros(3), np.cumsum(d, 0)])
        step = Rotation.from_rotvec(-d).as_matrix()
        Q = np.empty((len(self.t), 3, 3))
        Q[0] = np.eye(3)
        for i in range(len(step)):
            Q[i + 1] = step[i] @ Q[i]
            if i % 1000 == 999:
                u, _, vt = np.linalg.svd(Q[i + 1])
                Q[i + 1] = u @ vt
        self.Q = Q

    def attitude(self, t):
        """d(t) = A(t) d(start of log)."""
        t = np.atleast_1d(np.asarray(t, float)) + self.shift
        if t.min() < self.t[0] or t.max() > self.t[-1]:
            raise ValueError("Outside the gyro log")
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        return Rotation.from_rotvec(-self.w[i] * (t - self.t[i])[:, None]).as_matrix() @ self.Q[i]

    def between(self, t0, t1):
        return self.attitude(t1)[0] @ self.attitude(t0)[0].T

    def rate(self, t, window=0.02):
        """Mean rate over a window centred on t, rad/s in body axes."""
        t = np.asarray(t, float) + self.shift
        a, b = (np.stack([np.interp(t + s * window / 2, self.t, c) for c in self.cum.T], -1) for s in (-1, 1))
        return (b - a) / window
