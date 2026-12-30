"""Gyro and accelerometer in panorama axes, on the clock of the pictures."""

from pathlib import Path

import numpy as np

from ..camera.trailer import decode, exposures
from ..clock import frame_of_tick
from .data import recording
from .geom import expm, logm, unit


def corr_of(clip):
    """Raw gyro order (z, x, y) to panorama axes."""
    return np.array(recording(clip)["unit"]["axes"])[:, [2, 0, 1]]


def prefix(d):
    """P[i] = d[0] @ ... @ d[i-1], by parallel prefix products."""
    P = d.copy()
    k = 1
    while k < len(P):
        N = P.copy()
        N[k:] = P[:-k] @ P[k:]
        P = N
        k *= 2
    return np.concatenate([np.eye(3)[None], P])


class Gyro:
    from_pictures = False

    def __init__(self, clip, corr=None, bias=(0, 0, 0), axis=np.eye(3), gain=1.0):
        """Time of tick k = exposure stamp - half the shutter + clock: the stamp marks the end of the exposure of the middle row."""
        a = recording(clip)
        self.n = a["ticks"]
        st, imu, rec = decode(a["path"])
        corr = corr_of(clip) if corr is None else corr
        e = exposures(rec[4], st["first_frame_us"], imu)
        f = np.array([frame_of_tick(k, a["fps"]) for k in range(self.n)])
        row = np.searchsorted(e[:, 0], f)
        if row.max() >= len(e) or (e[row, 0] != f).any():
            raise SystemExit("The video lacks exposure times for some frames")
        self.t = e[row, 1] - 0.5 * e[row, 2] + a["unit"]["shift_s"]
        self.shutter = e[row, 2]
        self.ts = imu[:, 0]
        self.raw_g = np.radians(imu[:, 4:7])
        self.raw_a = imu[:, 1:4]
        self.set(corr, bias, axis, gain)

    def set(self, corr, bias, axis, gain):
        M = axis @ corr
        self.g = gain * self.raw_g[:, [2, 0, 1]] @ M.T + np.asarray(bias)
        self.a = self.raw_a[:, [2, 0, 1]] @ M.T
        d = 0.5 * (self.g[1:] + self.g[:-1]) * np.diff(self.ts)[:, None]
        self.Q = prefix(expm(d))

    def at(self, t):
        """Orientation (frame at the start of the video, from camera) at times t."""
        i = np.clip(np.searchsorted(self.ts, t) - 1, 0, len(self.ts) - 2)
        f = (t - self.ts[i])[..., None]
        return self.Q[i] @ expm((self.g[i] * f).reshape(-1, 3)).reshape(*np.shape(t), 3, 3)

    def rel(self, i, j):
        """Rays of frame j to rays of frame i."""
        return np.swapaxes(self.at(self.t[i]), -1, -2) @ self.at(self.t[j])

    def up(self, k, half=0.25):
        """Support acceleration (points up) in camera axes at frame k, averaged over +-half s with gyro rotation, and its spread."""
        s = np.linspace(-half, half, 101)
        T = self.t[k][:, None] + s
        A = np.stack([np.interp(T, self.ts, c) for c in self.a.T], -1)
        R = np.swapaxes(self.at(self.t[k]), -1, -2)[:, None] @ self.at(T)
        v = np.einsum("nsij,nsj->nsi", R, A)
        m = v.mean(1)
        return unit(m), np.linalg.norm(m, axis=1), v.std(1).max(-1)


SURE = 450  # flow cells that agree with a turn. On a hard walk, every turn that was over 1 degree wrong had fewer, except in turns over 230 degrees per second


class PictureTurns:
    """Stands in for the gyro of a stitched video: turns between quarter seconds measured in the pictures by flowfit.py, chained. Up is where the video has it.
    It is not independent of the pictures. The solve therefore runs with the switches gyro and gravity off, and no check may count it as a gyro."""

    from_pictures = True

    def __init__(self, clip):
        self.n = recording(clip)["ticks"]
        self.t = np.arange(self.n) / 24
        p = Path(clip) / "motion.npz"
        M = np.load(p)["M"] if p.exists() else np.zeros((0, 16))
        w = M[:, :3]
        self.unknown = ~(M[:, 9] >= SURE)
        self.Q = prefix(expm(np.nan_to_num(w)))

    def at(self, t):
        x = np.clip(np.asarray(t) * 4, 0, len(self.Q) - 1)
        i = np.minimum(x.astype(int), max(len(self.Q) - 2, 0))
        f = (x - i)[..., None]
        if len(self.Q) < 2:
            return np.broadcast_to(np.eye(3), (*np.shape(t), 3, 3))
        d = logm(np.swapaxes(self.Q[i], -1, -2) @ self.Q[i + 1])
        return self.Q[i] @ expm((d * f).reshape(-1, 3)).reshape(*np.shape(t), 3, 3)

    def rel(self, i, j):
        return np.swapaxes(self.at(self.t[i]), -1, -2) @ self.at(self.t[j])

    def sure(self, i, j):
        """Was the turn from tick i to a later tick j measured well?"""
        c = np.r_[0, np.cumsum(self.unknown)]
        a, b = np.asarray(i) // 6, -(-np.asarray(j) // 6)
        return c[np.minimum(b, len(c) - 1)] == c[np.minimum(a, len(c) - 1)]

    def up(self, k):
        k = np.asarray(k)
        return np.tile([0.0, -1.0, 0.0], (len(k), 1)), np.ones(len(k)), np.zeros(len(k))


def Imu(clip):
    return PictureTurns(clip) if recording(clip).get("video") else Gyro(clip)
