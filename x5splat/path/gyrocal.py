"""Gyro rate offset and axis tilt for SCORING, from the 80 image rotations of check_sync.py (LK tracks, no arm, no matches of any pipeline)."""

from pathlib import Path

import numpy as np

from .geom import expm, logm
from .imu import Imu, corr_of


def fit(clip, use=None):
    I = Imu(clip)
    z = np.load(Path(clip) / "sync_rot.npz")
    k, V = z["k"], z["R"]
    u = np.ones(len(k), bool) if use is None else use
    Rg = I.rel(k, k + 6)
    y = logm(np.swapaxes(Rg, 1, 2) @ V)
    A = np.concatenate([np.eye(3)[None] * (I.t[k + 6] - I.t[k])[:, None, None], np.swapaxes(Rg, 1, 2) - np.eye(3)], 2)
    w = np.ones(len(k))
    for _ in range(30):
        g = w[u]
        x = np.linalg.lstsq((A[u] * g[:, None, None]).reshape(-1, 6), (y[u] * g[:, None]).ravel(), rcond=None)[0]
        e = np.linalg.norm(A @ x - y, axis=1)
        w = 1 / (1 + (e / (1.5 * np.median(e[u]))) ** 2)
    return x, np.degrees(np.linalg.norm(y, axis=1)), np.degrees(e)


def calibrated(clip):
    I = Imu(clip)
    if I.from_pictures:
        return I
    x, *_ = fit(clip)
    I.set(corr_of(clip), x[:3], expm(x[3:]), 1.0)
    return I
