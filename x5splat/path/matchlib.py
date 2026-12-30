"""Exact mutual RootSIFT matching (uint8 descriptors) and spherical verification."""

import ctypes

import numpy as np

from ..build import load
from .geom import epifit, unit

_L = load("match")


def best(X, Y, ratio=0.8, geo=None):
    """Mutual nearest with ratio test. X, Y float32 unit rows. geo: (p, rotated q, direction or None, largest angle deg, band rad, extra band per sine of parallax)."""
    n, m = len(X), len(Y)
    if n < 2 or m < 2:
        return np.empty((0, 2), int)
    S = np.ascontiguousarray(X @ Y.T, np.float32)
    bj, bi = np.empty(n, np.int32), np.empty(m, np.int32)
    b1, b2 = np.empty(n, np.float32), np.empty(n, np.float32)
    P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    F = ctypes.c_float
    f4 = lambda a: np.ascontiguousarray(a, np.float32)
    if geo is None:
        _L.scan(P(S), n, m, None, None, None, F(0), F(0), F(0), 0, P(bj), P(b1), P(b2), P(bi))
    else:
        p, q, t, mx, band, ps = geo
        p, q, t2 = f4(p), f4(q.T), f4(np.zeros(3) if t is None else t)
        _L.scan(P(S), n, m, P(p), P(q), P(t2), F(np.cos(np.radians(mx))), F(band), F(ps), 1 if t is None else 2, P(bj), P(b1), P(b2), P(bi))
    da, db = np.sqrt(np.maximum(2 - 2 * b1, 0)), np.sqrt(np.maximum(2 - 2 * np.maximum(b2, -1), 0))
    k = np.flatnonzero((bi[bj] == np.arange(n)) & (da < ratio * db) & (b1 > 0.7))
    return np.stack([k, bj[k]], 1).astype(int)


def verify(p, q, seed=0, n=400, thr=np.radians(0.35), R0=None, rot_deg=None, t0=None):
    """RANSAC rotation+translation. With R0: rotation from gyro, 2-point translation. Without: 5-point via OpenCV-free 8-point linear on sphere,
    then epifit. Returns dict with R, t, inlier mask."""
    r = np.random.default_rng(seed)
    m = len(p)
    if m < 12:
        return None
    if R0 is not None:
        c = np.cross(p, q @ R0.T)
        ij = r.integers(m, size=(n, 2))
        T = np.cross(c[ij[:, 0]], c[ij[:, 1]])
        ok = np.linalg.norm(T, axis=1) > 1e-9
        T = unit(T[ok])
        if not len(T):
            return None
        den = np.linalg.norm(np.cross(T[:, None], p[None]), axis=2)
        den = np.sqrt(den**2 + np.linalg.norm(np.cross(T[:, None], (q @ R0.T)[None]), axis=2) ** 2) + 1e-6
        e = abs(T @ c.T) / den
        k = (e < 2 * thr).sum(1).argmax()
        f = epifit(p, q, R0, T[k], rot_sigma=np.radians(rot_deg or 0.5), scale=thr / 1.5)
    else:
        A = (p[:, :, None] * q[:, None, :]).reshape(m, 9)
        idx = np.stack([r.choice(m, 8, replace=False) for _ in range(n)])
        E = np.linalg.svd(A[idx])[2][:, -1].reshape(-1, 3, 3)
        u, s, v = np.linalg.svd(E)
        s[:] = [1, 1, 0]
        E = u * s[:, None] @ v
        Eq, Ep = np.einsum("nij,mj->nmi", E, q), np.einsum("nji,mj->nmi", E, p)
        num = abs((p[None] * Eq).sum(-1))
        den = np.sqrt((Eq**2).sum(-1) + (Ep**2).sum(-1)) + 1e-9
        k = (num / den < 1.5 * thr).sum(1).argmax()
        u, s, v = np.linalg.svd(E[k])
        u *= np.sign(np.linalg.det(u))
        v *= np.sign(np.linalg.det(v))
        Wm = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        good = num[k] / den[k] < 1.5 * thr
        c = []
        for Rk in (u @ Wm @ v, u @ Wm.T @ v):
            f = epifit(p[good], q[good], Rk, u[:, 2], scale=thr / 1.5, iters=3) if good.sum() >= 8 else None
            if f:
                c.append((f["sign"] * f["n"], f))
        if not c:
            return None
        f = max(c, key=lambda x: x[0])[1]
        f = epifit(p, q, f["R"], f["t"], scale=thr / 1.5)
    f["in"] = abs(f["r"]) < thr
    return f


def cover(p):
    """Occupied cells of a 16 x 8 equal-area grid on the sphere."""
    a = np.floor((np.arctan2(p[:, 0], p[:, 2]) / np.pi + 1) * 8).astype(int) % 16
    h = np.floor((p[:, 1] + 1) * 4).astype(int).clip(0, 7)
    return len(np.unique(a + 16 * h))
