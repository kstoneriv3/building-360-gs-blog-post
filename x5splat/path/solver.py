"""Spherical bundle adjustment with soft gyro, gravity, direction and speed priors. World up is +z."""

import ctypes

import numpy as np

from ..build import load
from .bigchol import cho_factor, cho_solve
from .geom import expm, logm, skew, unit

L = load("ba_lens")
L.cost.restype = ctypes.c_double


def P(a):
    return a.ctypes.data_as(ctypes.c_void_p)


f8 = lambda a: np.ascontiguousarray(a, np.float64)
LENS, HOLD = (
    None,
    None,
)  # set by run.py for the last solve only. LENS: rays to the place of the lens that saw them, camera axes, metres. HOLD: metres that each step between neighbour photos should have, kept on average through the solve; 0: that step does not count


def lens_on(T):
    if LENS is None:
        L.set_offsets(None, P(T.b))
        return
    if getattr(T, "lens_of", None) is not LENS:
        T.o = f8(LENS(T.b))
        T.lens_of = LENS
    L.set_offsets(P(T.o), P(T.b))


def held(C):
    """One number for how far the size is from HOLD, and how it changes with every camera: the mean of log(step / HOLD), longer steps counting more.
    Each step is bounded near 10%. In a plain sum, a few loosely tied photos swing out and take up the length while the rest shrinks."""
    t = np.diff(C, axis=0)
    d = np.linalg.norm(t, axis=1) + 1e-12
    w = HOLD / HOLD.sum()
    h = np.tanh(np.log(np.where(w > 0, d / np.maximum(HOLD, 1e-12), 1.0)) / 0.1)
    u = np.zeros((len(C), 6))
    q = t * (w * (1 - h * h) / d**2)[:, None]
    u[1:, 3:] += q
    u[:-1, 3:] -= q
    return 0.1 * (w * h).sum() / 1e-4, u.ravel() / 1e-4


class Tracks:
    """off: point offsets; cam, feat, b (unit ray), sg (radians) per observation."""

    def __init__(self, off, cam, b, sg, feat=None):
        self.off = np.ascontiguousarray(off, np.int64)
        self.cam = np.ascontiguousarray(cam, np.int32)
        self.b = f8(b)
        self.sg = f8(sg)
        self.feat = feat
        self.n = len(off) - 1

    def pt(self):
        return np.repeat(np.arange(self.n), np.diff(self.off))

    def subset(self, keep_obs, minlen=2):
        pt = self.pt()
        c = np.bincount(pt[keep_obs], minlength=self.n)
        gp = c >= minlen
        k = keep_obs & gp[pt]
        return Tracks(np.r_[0, np.cumsum(c[gp])], self.cam[k], self.b[k], self.sg[k], None if self.feat is None else self.feat[k]), gp, k


def triangulate(T, R, C):
    lens_on(T)
    X = np.zeros((T.n, 3))
    a = np.zeros(T.n)
    e = np.zeros(T.n)
    R, C = f8(R), f8(C)
    L.triangulate(T.n, P(T.off), P(T.cam), P(T.b), P(R), P(C), P(X), P(a), P(e))
    return X, a, e


def residuals(T, R, C, X):
    lens_on(T)
    per = np.zeros(len(T.cam))
    R, C, X = f8(R), f8(C), f8(X)
    L.cost(T.n, P(T.off), P(T.cam), P(T.b), P(T.sg), P(R), P(C), P(X), ctypes.c_double(2.0), P(per))
    return per * T.sg


def tangent(b):
    a = np.eye(3)[np.where(abs(b[:, 0]) < 0.6, 0, np.where(abs(b[:, 1]) < 0.6, 1, 2))]
    e = unit(a - (a * b).sum(1, keepdims=True) * b)
    return np.stack([e, np.cross(b, e)], 1)


class Priors:
    """rel: (i, j, R_ij, sigma rad); grav: (i, up in camera, sigma); dirs: (i, j, unit direction in camera i, sigma); speed: (i, j, log length, sigma, group);
    vel: (a, b, c, dt1, dt2, local speed, sigma), change of velocity between neighbouring steps as a share of the local walking speed.
    huber: names of terms with a convex Huber loss (threshold 1.5) in place of the letting-go Cauchy loss."""

    def __init__(self, rel=None, grav=None, dirs=None, speed=None, c=2.0, vel=None, huber=()):
        self.rel, self.grav, self.dirs, self.speed, self.c, self.vel, self.huber = rel, grav, dirs, speed, c, vel, set(huber)

    def terms(self, R, C):
        out = []
        self.kinds = []  # (cams list, residual m x d, jacobians list m x d x 6)
        if self.rel is not None and len(self.rel[0]):
            i, j, M, sg = self.rel
            r = logm(np.swapaxes(M, 1, 2) @ np.swapaxes(R[i], 1, 2) @ R[j]) / sg[:, None]
            Z = np.zeros((len(i), 3, 3))
            I = np.eye(3) / sg[:, None, None]
            self.kinds.append("g")
            out.append(
                (
                    (i, j),
                    r,
                    (
                        np.concatenate([-(np.swapaxes(R[j], 1, 2) @ R[i]) / sg[:, None, None], Z], 2),
                        np.concatenate([I * np.ones((len(i), 1, 1)), Z], 2),
                    ),
                )
            )
        if self.grav is not None and len(self.grav[0]):
            i, u, sg = self.grav
            v = R[i][:, 2]
            B = tangent(u) / sg[:, None, None]
            self.kinds.append("u")
            out.append(((i,), np.einsum("nij,nj->ni", B, v), (np.concatenate([B @ skew(v), np.zeros((len(i), 2, 3))], 2),)))
        for kind, q in (("d", self.dirs), ("s", self.speed)):
            if q is None or not len(q[0]):
                continue
            i, j = q[0], q[1]
            t = C[j] - C[i]
            v = np.einsum("nji,nj->ni", R[i], t)
            d = np.linalg.norm(v, axis=1) + 1e-9
            Rt = np.swapaxes(R[i], 1, 2)
            if kind == "d":
                u = v / d[:, None]
                B = tangent(q[2]) / q[3][:, None, None]
                r = np.einsum("nij,nj->ni", B, u)
                back = (u * q[2]).sum(1) < 0
                n = np.linalg.norm(r, axis=1) + 1e-9
                r = np.where(back[:, None], r * ((2 / q[3] - n) / n)[:, None], r)
                G = B @ (np.eye(3) - u[:, :, None] * u[:, None]) / d[:, None, None]
                Ji = np.concatenate([G @ skew(v), -G @ Rt], 2)
                Jj = np.concatenate([np.zeros_like(G), G @ Rt], 2)
            else:
                e = np.log(d) - q[2]
                g = q[4]
                e = e - self.alpha(e, g)
                r = (e / q[3])[:, None]
                G = (t / d[:, None] ** 2 / q[3][:, None])[:, None]
                z = np.zeros_like(G)
                Ji, Jj = np.concatenate([z, -G], 2), np.concatenate([z, G], 2)
            self.kinds.append(kind)
            out.append(((i, j), r, (Ji, Jj)))
        if self.vel is not None and len(self.vel[0]):
            a, b, c, d1, d2, v0, sg = self.vel[:7]
            k = 1 / (v0 * sg)
            k = k * self.size0()[self.velgroup()] / self.size(C)[0][self.velgroup()]
            r = ((C[c] - C[b]) / d2[:, None] - (C[b] - C[a]) / d1[:, None]) * k[:, None]
            I = np.concatenate([np.zeros((3, 3)), np.eye(3)], 1)[None]
            self.kinds.append("v")
            out.append(((a, b, c), r, tuple(I * q[:, None, None] for q in (k / d1, -k / d1 - k / d2, k / d2))))
        return out

    # The walking speed in the motion term follows the size of the path (mean step, per walk), so that this term cannot make a path shorter.
    def velgroup(self):
        return self.vel[7] if len(self.vel) > 7 else np.zeros(len(self.vel[0]), int)

    geomean = False  # size of a group: sum of its steps, or their geometric mean (one frame that flies off then changes it by a few per cent only)

    def size(self, C):
        if self.geomean:
            a, b = self.vel[0], self.vel[1]
            g = self.velgroup()
            n = g.max() + 1
            t = C[b] - C[a]
            q = (t**2).sum(1) + (0.3 * self.vel[5] * self.vel[3]) ** 2
            c = np.bincount(g, minlength=n)
            S = np.exp(np.bincount(g, 0.5 * np.log(q), n) / c)
            return S, t / q[:, None] / c[g][:, None] * S[g][:, None]
        a, b = self.vel[0], self.vel[1]
        g = self.velgroup()
        n = g.max() + 1
        t = C[b] - C[a]
        d = np.linalg.norm(t, axis=1)
        S = np.array([d[g == k].sum() for k in range(n)])
        return S + 1e-12, t / (d[:, None] + 1e-12)

    def size0(self):
        if not hasattr(self, "S0"):
            self.S0 = np.array([(self.vel[5] * self.vel[3])[self.velgroup() == k].sum() for k in range(self.velgroup().max() + 1)])
        return self.S0

    def loss(self, r, kind, h=1.5):
        q = (r**2).sum(1)
        if kind in self.huber:
            n = np.sqrt(q) + 1e-12
            return np.where(n < h, q, 2 * h * n - h * h), np.minimum(1, h / n)
        return self.c**2 * np.log1p(q / self.c**2), 1 / (1 + q / self.c**2)

    @staticmethod
    def alpha(e, g):
        return np.array([np.median(e[g == k]) if (g == k).any() else 0 for k in range(g.max() + 1)])[g]

    def cost(self, R, C):
        t = self.terms(R, C)
        return sum(self.loss(r, k)[0].sum() for (_, r, _), k in zip(t, self.kinds))

    def add(self, R, C, H, g):
        n = len(R)
        H4 = H.reshape(n, 6, n, 6)
        G = g.reshape(n, 6)
        t = self.terms(R, C)
        for (cams, r, J), kd in zip(t, self.kinds):
            w = self.loss(r, kd)[1]
            for a, Ja in zip(cams, J):
                np.add.at(G, a, np.einsum("nki,nk,n->ni", Ja, r, w))
                for b, Jb in zip(cams, J):
                    B = np.einsum("nki,nkj,n->nij", Ja, Jb, w)
                    np.add.at(H4.transpose(0, 2, 1, 3), (a, b), B)
            if kd == "v":  # the size itself depends on every step: r = r0 S0/S, so J = J0 - r u', u = d log S / dC
                S, u = self.size(C)
                q = self.velgroup()
                for k_ in range(len(S)):
                    m = q == k_
                    U_ = np.zeros((n, 6))
                    np.add.at(U_[:, 3:], self.vel[1][m], u[m] / S[k_])
                    np.add.at(U_[:, 3:], self.vel[0][m], -u[m] / S[k_])
                    G0 = np.zeros((n, 6))
                    for a, Ja in zip(cams, J):
                        np.add.at(G0, a[m], np.einsum("nki,nk,n->ni", Ja[m], r[m], w[m]))
                    e = float((w[m] * (r[m] ** 2).sum(1)).sum())
                    U_, G0 = U_.ravel(), G0.ravel()
                    g -= e * U_
                    i_ = np.flatnonzero(abs(U_) + abs(G0))
                    H[np.ix_(i_, i_)] += e * np.outer(U_[i_], U_[i_]) - np.outer(U_[i_], G0[i_]) - np.outer(G0[i_], U_[i_])


def mirror(S, b=1500):
    """Upper half copied to the lower half in place: same numbers as triu(S) + triu(S, 1).T, without two more copies of S."""
    for a in range(0, len(S), b):
        e = a + b
        S[e:, a:e] = S[a:e, e:].T
        q = np.triu(S[a:e, a:e])
        S[a:e, a:e] = q + np.triu(q, 1).T


def bundle(T, R, C, X, pri, iters=20, c=2.0, fix_rot=False, tol=1e-4, log=None, lam=1e-3):
    """LM. Gauge: first camera's position and heading, and scale, are held by a tiny damping; overall scale is restored to the input median step. The middle of the cameras becomes the origin."""
    lens_on(T)
    R, C, X = f8(R).copy(), f8(C).copy(), f8(X).copy()
    n = len(R)
    cc = ctypes.c_double(c)
    F = lambda R, C, X: (
        L.cost(T.n, P(T.off), P(T.cam), P(T.b), P(T.sg), P(R), P(C), P(X), cc, None)
        + pri.cost(R, C)
        + (held(C)[0] ** 2 if HOLD is not None else 0.0)
    )
    f = F(R, C, X)
    f0 = f
    step0 = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))
    it = 0
    bad = 0
    while it < iters:
        S = np.zeros((6 * n, 6 * n))
        g = np.zeros(6 * n)
        L.build(n, T.n, P(T.off), P(T.cam), P(T.b), P(T.sg), P(R), P(C), P(X), cc, ctypes.c_double(lam), P(S), P(g))
        i = np.arange(6 * n)
        mirror(S)
        pri.add(R, C, S, g)
        if HOLD is not None:
            e_, u_ = held(C)
            i_ = np.flatnonzero(u_)
            S[np.ix_(i_, i_)] += np.outer(u_[i_], u_[i_])
            g += e_ * u_
        dg = S[i, i].copy()
        S[i, i] += lam * dg + 1e-9 * np.median(dg[dg > 0]) + 1e-12
        if fix_rot:
            k = np.arange(6 * n).reshape(n, 6)[:, :3].ravel()
            S[k] = 0
            S[:, k] = 0
            S[k, k] = 1
            g[k] = 0
        try:
            d = -cho_solve(cho_factor(S, overwrite_a=True, check_finite=False), g)
        except np.linalg.LinAlgError:
            lam *= 10
            bad += 1
            it += 1
            continue
        dX = np.zeros_like(X)
        L.back(T.n, P(T.off), P(T.cam), P(T.b), P(T.sg), P(R), P(C), P(X), cc, ctypes.c_double(lam), P(d), P(dX))
        d = d.reshape(n, 6)
        R1, C1, X1 = f8(R @ expm(d[:, :3])), f8(C + d[:, 3:]), f8(X + dX)
        f1 = F(R1, C1, X1)
        it += 1
        if f1 < f:
            done = (f - f1) < tol * f
            R, C, X, f, lam, bad = R1, C1, X1, f1, max(lam / 5, 1e-8), 0
        else:
            lam *= 8
            bad += 1
            done = bad > 6
        if done:
            break
    s = (
        1.0 if LENS is not None else step0 / max(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)), 1e-12)
    )  # with a lens distance the model is in metres
    if log is not None:
        log.append(dict(iterations=it, cost0=f0, cost=f))
    m = C.mean(
        0
    )  # nothing holds the position of the model: every solve lets the path shrink about its own middle, and stretching it back about the origin would push it further away each time
    return R, (C - m) * s, (X - m) * s
