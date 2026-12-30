"""Steps after matching: gyro calibration, tracks, rotation averaging and the first path."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import splittracks
from .bigchol import cho_factor, cho_solve
from .geom import epifit, expm, logm, unit
from .imu import corr_of
from .pipeline import D2, S_GYRO
from .solver import Priors, Tracks, bundle, residuals, triangulate


def calibrate(r):
    """Gyro rate offset and axis tilt for this clip, from image rotations of neighbour pairs outside held blocks. Applied to all gyro use."""
    a, y = [], []
    for (i, j), e in r.E.items():
        if e is None or e["n"] < 60 or r.s[j] - r.s[i] > 1.01 or not r.gyro_ok(i, j)[0]:
            continue
        m = e["m"]
        f = epifit(r.ray[r.F(i)][m[:, 0]], r.ray[r.F(j)][m[:, 1]], e["R"], e["t"], scale=D2(0.2), iters=8)
        Rg = r.I.rel(r.k[i], r.k[j])
        a.append(np.concatenate([np.eye(3) * (r.s[j] - r.s[i]), Rg.T - np.eye(3)], 1))
        y.append(logm(Rg.T @ f["R"]))
    A, y = np.array(a), np.array(y)
    w = np.ones(len(y))
    before = np.degrees(np.median(np.linalg.norm(y, axis=1)))
    for _ in range(20):
        x = np.linalg.lstsq((A * w[:, None, None]).reshape(-1, 6), (y * w[:, None]).ravel(), rcond=None)[0]
        e = np.linalg.norm(A @ x - y, axis=1)
        s = 1.5 * np.median(e)
        w = 1 / (1 + (e / s) ** 2)
    # R_true = R_gyro(rate + bias) in axes tilted by x[3:]
    r.I.set(corr_of(r.clip), x[:3], expm(x[3:]), 1.0)
    r.log.add(
        "2 gyro calibration",
        pairs=len(y),
        offset_deg_s=np.degrees(x[:3]).round(4),
        axis_tilt_deg=np.degrees(x[3:]).round(3),
        pair_error_before_deg=before.round(4),
        after_deg=np.degrees(np.median(e)).round(4),
    )


def apply_lk(r, edges):
    """One shift per feature that best satisfies every pair's refined offset (a small sparse least squares in gyro-aligned axes)."""
    from scipy.sparse import coo_matrix, eye
    from scipy.sparse.linalg import cg

    Q = r.I.at(r.I.t[r.k])
    A, B, S = [], [], []
    for i, j in edges:
        d = r.E[i, j]
        g = d["lkok"]
        A.append(r.off[i] + d["m"][g, 0])
        B.append(r.off[j] + d["m"][g, 1])
        S.append(d["shift"][g] @ Q[j].T)
    A, B, S = map(np.concatenate, (A, B, S))
    N = r.off[-1]
    m = np.arange(len(A))
    G = coo_matrix((np.r_[np.ones(len(A)), -np.ones(len(A))], (np.r_[m, m], np.r_[B, A])), (len(A), N)).tocsr()
    H = G.T @ G + 0.02 * eye(N)
    x = np.stack([cg(H, G.T @ S[:, c], rtol=1e-4)[0] for c in range(3)], 1)
    im = np.repeat(np.arange(r.n), np.diff(r.off))
    r.ray = unit(r.ray + np.einsum("nji,nj->ni", Q[im], x))
    return len(A), np.degrees(np.median(np.linalg.norm(x[np.unique(np.r_[A, B])], axis=1)))


def tracks(r, edges, minlen=3):
    if r.on.split_tracks:
        return splittracks.tracks(r, edges, minlen)  # a track that meets a picture twice is cut at its weakest matches
    A, B = [], []
    for i, j in edges:
        m = r.E[i, j]["m"]
        A.append(r.off[i] + m[:, 0])
        B.append(r.off[j] + m[:, 1])
    A, B = np.concatenate(A), np.concatenate(B)
    N = r.off[-1]
    lab = connected_components(coo_matrix((np.ones(len(A), np.int8), (A, B)), (N, N)), False)[1]
    f = np.unique(np.r_[A, B])
    im = np.searchsorted(r.off, f, side="right") - 1
    l = lab[f]
    o = np.lexsort((im, l))
    f, im, l = f[o], im[o], l[o]
    same = (l[1:] == l[:-1]) & (im[1:] == im[:-1])
    bad = np.unique(l[1:][same])
    k = ~np.isin(l, bad)
    f, im, l = f[k], im[k], l[k]
    c = np.unique(l, return_inverse=True, return_counts=True)
    k = c[2][c[1]] >= minlen
    f, im, l = f[k], im[k], l[k]
    n = np.unique(l, return_counts=True)[1]
    return Tracks(np.r_[0, np.cumsum(n)], im, r.ray[f], np.full(len(f), D2(0.05 if r.on.fine_correction else 0.06)), f), len(bad)


def priors(r, rot=True, dirs=True, speed=False, chainonly=True):
    i = np.arange(r.n - 1)
    rel = grav = dr = sp = None
    if r.on.gyro and rot:
        g = r.gyro_ok(i, i + 1)
        a = i[g]
        rel = (a, a + 1, r.I.rel(r.k[a], r.k[a + 1]), S_GYRO(r.s[a + 1] - r.s[a]))
    if r.on.gravity:
        u, nrm, sd = r.I.up(r.k)
        a = np.flatnonzero(~r.heldacc)
        grav = (a, u[a], D2(np.clip(2 + 40 * abs(nrm[a] - 1) + 5 * sd[a], 2, 15)))
    if r.on.flow and (dirs or speed):
        q = [(a, r.flow_motion(a, a + 1, r.on.gyro)) for a in i]
        q = [(a, m) for a, m in q if m and m["sig"] < 30]
        if dirs and q:
            dr = (
                np.array([a for a, _ in q]),
                np.array([a + 1 for a, _ in q]),
                np.array([m["t"] for _, m in q]),
                D2(np.array([2 * m["sig"] for _, m in q])),
            )
        z = [(a, m) for a, m in q if np.isfinite(m["len"])]
        if speed and z:
            sp = (
                np.array([a for a, _ in z]),
                np.array([a + 1 for a, _ in z]),
                np.log(np.array([max(m["len"], 1e-4) for _, m in z])),
                np.full(len(z), 0.35),
                np.zeros(len(z), int),
            )
    return Priors(rel, grav, dr, sp)


def rotavg(r, edges, pri, R0, iters=25):
    """Robust rotation averaging with soft gyro and gravity."""
    i = np.array([e[0] for e in edges])
    j = np.array([e[1] for e in edges])
    M = np.array([r.E[e]["R"] for e in edges])
    sg = D2(np.clip(4 / np.sqrt([r.E[e]["n"] for e in edges]), 0.1, 1.0))
    q = pri.rel
    if q is not None:
        i, j, M, sg = np.r_[i, q[0]], np.r_[j, q[1]], np.concatenate([M, q[2]]), np.r_[sg, q[3]]
    P_ = Priors((i, j, M, sg), pri.grav)
    R = R0.copy()
    C = np.zeros((r.n, 3))
    f = P_.cost(R, C)
    lam = 1e-4
    for _ in range(iters):
        H = np.zeros((6 * r.n,) * 2)
        g = np.zeros(6 * r.n)
        P_.add(R, C, H, g)
        k = np.arange(6 * r.n).reshape(-1, 6)[:, :3].ravel()
        H, g = H[np.ix_(k, k)], g[k]
        H[np.arange(len(k)), np.arange(len(k))] *= 1 + lam
        H[np.arange(len(k)), np.arange(len(k))] += 1e-3
        R1 = R @ expm(-cho_solve(cho_factor(H, overwrite_a=True), g).reshape(-1, 3))
        f1 = P_.cost(R1, C)
        if f1 < f:
            d = f - f1
            R, f, lam = R1, f1, lam / 3
        else:
            lam *= 10
            d = 1e9
        if d < 1e-5 * f or lam > 1e6:
            break
    return R


def level(R, up):
    """Rotate the world so that gravity is +z."""
    v = unit(np.median(np.einsum("nij,nj->ni", R, up), axis=0))
    a = np.cross(v, [0, 0, 1])
    s = np.linalg.norm(a)
    return expm(a / max(s, 1e-12) * np.arctan2(s, v[2])) @ R


def start_rot(r, edges):
    """Chained rotations: gyro, or image rotation where the gyro is withheld."""
    R = [np.eye(3)]
    for i in range(r.n - 1):
        e = r.E.get((i, i + 1))
        if r.on.gyro and r.gyro_ok(i, i + 1)[0]:
            M = r.I.rel(r.k[i], r.k[i + 1])
        elif e:
            M = e["R"]
        else:
            fm = r.flow_motion(i, i + 1, False) if r.on.flow else None
            M = fm["R"] if fm else np.eye(3)
        R.append(R[-1] @ M)
    return level(np.array(R), r.I.up(r.k)[0]) if r.on.gravity else np.array(R)


def moved(A, B):
    """Distance of every camera between two paths after a similarity fit, in usual steps."""
    x, y = A - A.mean(0), B - B.mean(0)
    u, s, v = np.linalg.svd(y.T @ x)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    c = (s * d).sum() / max((x**2).sum(), 1e-12)
    return np.linalg.norm(c * x @ (u * d @ v).T - y, axis=1) / np.median(np.linalg.norm(np.diff(B, axis=0), axis=1))


def perturb(r, C, seed, share=1.0):
    """Small random change of the start: one draw of the chain's own error (0.12 deg per root second of turning, scale by link strength), times share."""
    if not seed or not share:
        return C
    g = np.random.default_rng(900 + seed)
    dt = np.diff(r.s)
    n = np.array([r.E[a, a + 1]["n"] if r.E.get((a, a + 1)) else 1 for a in range(r.n - 1)])
    sc = np.clip(0.5 / np.sqrt(np.maximum(n, 1)), 0.015, 0.5)
    Q = expm(np.cumsum(g.normal(size=(r.n - 1, 3)) * (D2(0.12) * np.sqrt(dt))[:, None], 0) * share)
    L_ = np.exp(np.cumsum(g.normal(size=r.n - 1) * sc) * share)
    return C[0] + np.concatenate([np.zeros((1, 3)), np.cumsum(np.einsum("nij,nj->ni", Q, np.diff(C, axis=0)) * L_[:, None], 0)])


def refine(r, T, R, C, pri, stages=((1.5, 1.0), (0.6, 0.4), (0.3, 0.25)), iters=12, X=None):
    """Triangulate, filter by angle, adjust; repeated with tighter limits (degrees)."""
    log = []
    for lim, _ in stages:
        X, a, e = triangulate(T, R, C)
        rs = np.degrees(residuals(T, R, C, X))
        pt = T.pt()
        keep = (rs < lim) & (a[pt] > 1.0) & np.isfinite(X).all(1)[pt]
        U, gpt, _ = T.subset(keep, 3)
        U = Tracks(U.off, U.cam, U.b, np.maximum(U.sg, D2(lim / 6)), U.feat)
        R, C, X1 = bundle(U, R, C, X[gpt], pri, iters, log=log)
    X, a, e = triangulate(T, R, C)
    rs = np.degrees(residuals(T, R, C, X))
    keep = (rs < 0.5) & (a[T.pt()] > 1.0)
    U, gpt, _ = T.subset(keep, 3)
    return R, C, U, X[gpt], log


def chain_path(r, edges):
    """Gyro and flow path, then a quick bundle adjustment on the neighbour graph."""
    t = np.zeros((r.n, 3))
    R = start_rot(r, edges)
    full = priors(r, speed=True)
    R = rotavg(r, edges, full, R)
    sp = {a: (m["t"], m["len"]) for a in range(r.n - 1) if r.on.flow and (m := r.flow_motion(a, a + 1, r.on.gyro))}
    ln = np.array([sp[a][1] if a in sp else np.nan for a in range(r.n - 1)])
    par = ln if np.isfinite(ln).any() else np.array([sp[a][1] if a in sp else np.nan for a in range(r.n - 1)])
    med = np.nanmedian(par) if np.isfinite(par).any() else 1.0
    miss = 0
    for a in range(r.n - 1):
        e = r.E.get((a, a + 1))
        d = e["t"] if e and e["sigt"] < 5 else sp[a][0] if a in sp else (e["t"] if e else np.zeros(3))
        L_ = par[a] if np.isfinite(par[a]) else med * (r.s[a + 1] - r.s[a])
        miss += not np.isfinite(par[a])
        t[a + 1] = t[a] + R[a] @ d * L_
    T, bad = tracks(r, edges)
    R, C, U, X, log = refine(r, T, R, t, full, ((4.0, 0), (1.5, 0), (0.5, 0)), 10)
    r.log.add(
        "5 chain and quick bundle adjustment",
        links=len(edges),
        tracks=T.n,
        double_tracks_dropped=bad,
        steps_without_speed=int(miss),
        iterations=[l["iterations"] for l in log],
    )
    return R, C, T
