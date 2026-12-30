"""Size of a finished path from the accelerometer.
Over one second the up and down of walking averages out. So every quarter-second picture between two solved cameras gets its own pose, from 3D points of the path
followed into it. Then C(t+h) - 2 C(t) + C(t-h) = acceleration, weighted over the half second around t. Windows of 10 s give path units per metre; windows with too little motion or a poor fit give nothing."""

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

from . import pipeline as pl
from .geom import expm, skew, unit
from .pipeline import D2
from .solver import residuals, tangent, triangulate
from .workers import Pool

CTX = None
WIN, HOP, LEAST = 240, 120, 3


def samp(im, v):
    x = (np.arctan2(v[..., 0], v[..., 2]) / (2 * np.pi) + 0.5) * 1600 - 0.5
    y = (np.arcsin(np.clip(unit(v)[..., 1], -1, 1)) / np.pi + 0.5) * 800 - 0.5
    return cv2.remap(
        im, (x % 1600).astype(np.float32), np.clip(y, 0, 799).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    ).astype(np.float64)


def follow(A, B, p, dp, Rab, q0):
    """Points p of picture A (corrected rays, dp to raw) found in B near raw rays q0. Rab: rays of B to rays of A. Two levels. Returns raw rays and a flag."""
    h = 6
    c = q0 @ Rab.T
    s = np.zeros((len(p), 2))
    e1 = unit(np.cross(np.array([0, 1.0, 0]) + 1e-3, p))
    e2 = np.cross(p, e1)
    f1 = unit(e1 - (e1 * c).sum(1, keepdims=True) * c)
    f2 = np.cross(c, f1)
    for st, a, b, n_ in ((D2(0.45), cv2.GaussianBlur(A, (0, 0), 1.0), cv2.GaussianBlur(B, (0, 0), 1.0), 6), (D2(0.225), A, B, 6)):
        g = np.arange(-h, h + 1) * st
        gx, gy = [x.ravel() for x in np.meshgrid(g, g)]
        T = samp(a, dp[:, None] + p[:, None] + gx[None, :, None] * e1[:, None] + gy[None, :, None] * e2[:, None])
        Tn = T - T.mean(1, keepdims=True)
        ts = Tn.std(1) + 1e-6
        n = 2 * h + 1
        dy, dx = np.gradient(Tn.reshape(-1, n, n), st, axis=(1, 2))
        dx, dy = dx.reshape(len(p), -1), dy.reshape(len(p), -1)
        H = np.stack(
            [np.stack([(dx * dx).sum(1), (dx * dy).sum(1)], 1), np.stack([(dx * dy).sum(1), (dy * dy).sum(1)], 1)], 1
        ) + 1e-6 * np.eye(2)
        for _ in range(n_):
            J = samp(
                b, (c[:, None] + (gx[None] + s[:, :1])[..., None] * f1[:, None] + (gy[None] + s[:, 1:])[..., None] * f2[:, None]) @ Rab
            )
            J = J - J.mean(1, keepdims=True)
            js = J.std(1) + 1e-6
            er = J * (ts / js)[:, None] - Tn
            s -= np.linalg.solve(H, np.stack([(dx * er).sum(1), (dy * er).sum(1)], 1)[..., None])[..., 0]
            s = np.clip(np.nan_to_num(s), -D2(4), D2(4))
    ncc = (J * Tn).mean(1) / js / ts
    return unit(q0 + (s[:, :1] * f1 + s[:, 1:] * f2) @ Rab), (ncc > 0.8) & (np.linalg.norm(s, axis=1) < D2(3)) & (ts > 1.5)


def resect(X, b, R, c, iters=10):
    """Pose of one picture from 3D points and rays."""
    B = tangent(b)
    for it in range(iters):
        v = (X - c) @ R
        d = np.linalg.norm(v, axis=1) + 1e-9
        u = v / d[:, None]
        r = np.einsum("nij,nj->ni", B, u)
        sc = D2(0.5 if it < 3 else 0.1)
        w = 1 / (1 + (r**2).sum(1) / sc**2) ** 2
        P_ = np.einsum("nij,njk->nik", B, np.eye(3) - u[:, :, None] * u[:, None]) / d[:, None, None]
        J = np.concatenate([np.einsum("nij,njk->nik", P_, skew((X - c) @ R)), -np.einsum("nij,kj->nik", P_, R)], 2)
        H = np.einsum("nki,nkj,n->ij", J, J, w)
        s = np.sqrt(np.diag(H)) + 1e-12
        x = -np.linalg.solve(H / s[:, None] / s + 1e-9 * np.eye(6), np.einsum("nki,nk,n->i", J, r, w) / s) / s
        R = R @ expm(x[None, :3])[0]
        c = c + x[3:]
    e = np.degrees(np.linalg.norm(r, axis=1))
    return R, c, int((e < 0.2).sum()), float(np.median(e))


def _track(i):
    """Points of cameras i and i + 1 followed into the pictures between them."""
    cv2.setNumThreads(1)
    r, R, C, F, P3 = CTX
    ks = np.arange(r.k[i] + 6, r.k[i + 1], 6)
    out = []
    for k in ks:
        a = (k - r.k[i]) / (r.k[i + 1] - r.k[i])
        Rk = R[i] @ r.I.rel(r.k[i], k)
        c = C[i] * (1 - a) + C[i + 1] * a
        B = pl.grey(r.clip, k)
        f_, q_ = [], []
        for j in (i, i + 1):
            f = F[j]
            if len(f) == 0 or B is None:
                continue
            v = (P3[f] - c) @ Rk
            q = unit(v)
            z, ok = follow(r.img(j), B, r.ray[f], r.raw[f] - r.ray[f], R[j].T @ Rk, q)
            f_.append(f[ok])
            q_.append(z[ok])
        if f_:
            f = np.concatenate(f_)
            q = np.concatenate(q_)
            out.append((int(k), f, q))
    return i, out


def _pose(a):
    k, i, f, q = a
    r, R, C, F, P3 = CTX
    g = np.isfinite(P3[f, 0])
    if g.sum() < 20:
        return None
    t = (k - r.k[i]) / (r.k[i + 1] - r.k[i])
    x = resect(P3[f[g]], q[g], R[i] @ r.I.rel(r.k[i], k), C[i] * (1 - t) + C[i + 1] * t)
    return (k, *x) if x[2] >= 20 and x[3] < 0.25 else None


def spread(v, n):
    """At most n of the rays, evenly over the sphere."""
    c = np.floor((v[:, 1] + 1) * 5).astype(int).clip(0, 9) * 20 + np.floor((np.arctan2(v[:, 0], v[:, 2]) / np.pi + 1) * 10).astype(int) % 20
    o = np.argsort(c, kind="stable")
    u, s, m = np.unique(c[o], return_index=True, return_counts=True)
    rk = np.empty(len(c), int)
    rk[o] = np.arange(len(c)) - np.repeat(s, m)
    return np.argsort(rk, kind="stable")[:n]


def poses4(r, R, C, T):
    """Poses at every quarter-second picture."""
    global CTX
    X, an, e = triangulate(T, R, C)
    rs_ = np.degrees(residuals(T, R, C, X))
    p = T.pt()
    n = np.bincount(p, minlength=T.n)
    good = (np.bincount(p, rs_ < 0.3, minlength=T.n) >= np.maximum(3, 0.6 * n)) & (an > 1.0) & np.isfinite(X).all(1)
    P3 = np.full((r.off[-1], 3), np.nan)
    g = good[p] & (rs_ < 0.3)
    P3[T.feat[g]] = X[p[g]]
    F = []
    for i in range(r.n):
        f = np.arange(r.off[i], r.off[i + 1])[np.isfinite(P3[r.off[i] : r.off[i + 1], 0])]
        F.append(f[spread(r.ray[f], 200)] if len(f) else f)
    CTX = (r, R, C, F, P3)
    todo = [i for i in range(r.n - 1) if 6 < r.k[i + 1] - r.k[i] <= 48]
    with Pool() as P_:
        y = [z for z in map(_pose, [(k, i, f, q) for i, o in P_.map(_track, todo, 8) for k, f, q in o]) if z]
    k = np.r_[r.k, [z[0] for z in y]].astype(int)
    o = np.argsort(k)
    return (
        k[o],
        np.concatenate([R, np.array([z[1] for z in y]).reshape(-1, 3, 3)])[o],
        np.concatenate([C, np.array([z[2] for z in y]).reshape(-1, 3)])[o],
    )


def profile(I, k, R, C, win=WIN, hop=HOP, h=6):
    """Rows (middle frame, path units per metre, relative error, samples used, share explained); lever arm from the accelerometer to the camera is fitted once."""
    pos = np.full(int(k[-1]) + h + 2, -1)
    pos[k] = np.arange(len(k))
    m = np.flatnonzero((pos[np.maximum(k - h, 0)] >= 0) & (pos[k + h] >= 0) & (k >= h))
    f = k[m]
    lo, hi = pos[f - h], pos[f + h]
    t0, t1, t2 = I.t[f - h], I.t[f], I.t[f + h]
    y = C[hi] - 2 * C[m] + C[lo] - (((t2 - t1) - (t1 - t0)) / (t1 - t0))[:, None] * (C[m] - C[lo])
    H = (t2 - t0).mean() / 2
    u = (np.arange(61) - 30) / 30
    w = 1 - abs(u)
    w = w / w.sum() * H * H
    tt = t1[:, None] + u * H
    A = np.stack([np.interp(tt, I.ts, c) for c in I.a.T], -1)
    Rt = np.swapaxes(I.at(t1), 1, 2)[:, None] @ I.at(tt)
    a = np.einsum("nij,nj->ni", R[m], np.einsum("s,nsij,nsj->ni", w, Rt, A))
    L = R[hi] - 2 * R[m] + R[lo]
    seg = np.split(np.arange(len(f)), np.flatnonzero(np.diff(f) > 24) + 1)
    sm = lambda x: np.concatenate(
        [x[s] - uniform_filter1d(uniform_filter1d(x[s], 9, axis=0, mode="nearest"), 9, axis=0, mode="nearest") for s in seg]
    )
    y, a, L = sm(y), sm(a), sm(L.reshape(len(L), -1)).reshape(L.shape)
    # size differs along the walk, so lever arm (metres) and window sizes are found in turn
    s = np.full(len(f), np.median(np.linalg.norm(y, axis=1)) / max(np.median(np.linalg.norm(a, axis=1)), 1e-12))
    lev = np.zeros(3)
    for _ in range(6):
        e = y / s[:, None] - a - L @ lev
        n = np.linalg.norm(e, axis=1)
        g = n < 4 * np.median(n)
        lev = np.linalg.lstsq(L[g].reshape(-1, 3) + 0, (y / s[:, None] - a)[g].ravel(), rcond=None)[0]
        o = []
        z = a + L @ lev
        for b in range(int(f[0]), max(int(f[-1]) - win, int(f[0])) + 1, hop):
            q = np.flatnonzero((f >= b) & (f < b + win))
            if len(q) < 16:
                continue
            for _i in range(4):
                v = (z[q] * y[q]).sum() / max((z[q] ** 2).sum(), 1e-18)
                n = np.linalg.norm(y[q] - v * z[q], axis=1)
                g = n < 4 * np.median(n)
                q_ = q[g]
                v = (z[q_] * y[q_]).sum() / max((z[q_] ** 2).sum(), 1e-18)
                if g.all():
                    break
                q = q_
            rr = y[q] - v * z[q]
            o.append(
                (
                    b + win / 2,
                    v,
                    np.sqrt((rr**2).sum() / max(3 * len(q) - 1, 1) / max((z[q] ** 2).sum(), 1e-18)) / max(abs(v), 1e-12),
                    len(q),
                    1 - (rr**2).sum() / max((y[q] ** 2).sum(), 1e-18),
                )
            )
        o = np.array(o).reshape(-1, 5)
        ok = (o[:, 1] > 0) & (o[:, 2] < 0.05)
        if ok.sum() < 2:
            return o, lev
        s = np.exp(np.interp(f, o[ok, 0], np.log(o[ok, 1])))
    return o, lev


def per_unit(r, R, C, U):
    """Path units per metre: the median over the good windows, or None if there are too few of them."""
    k, Rk, Ck = poses4(r, R, C, U)
    o, _ = profile(r.I, k, Rk, Ck)
    ok = (o[:, 1] > 0) & (o[:, 2] < 0.05) & (o[:, 4] > 0.7)
    u = o[ok, 1] / 9.80665 if len(o) else []
    m = float(np.median(u)) if len(u) else 0.0
    return dict(
        units_per_metre=m if len(u) >= LEAST else None,
        good_windows=len(u),
        windows=len(o),
        size_error_percent_p90=round(float(100 * np.percentile(abs(np.log(u / m)), 90)), 2) if len(u) >= LEAST else None,
    )
