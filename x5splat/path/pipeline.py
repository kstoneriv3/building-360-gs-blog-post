"""One walk: its features, gyro and flow, and the matching of neighbouring pictures."""

import json
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from .. import settings
from . import audit, sky
from .data import depth, grey
from .flowfit import COL
from .geom import angdeg, epifit, expm, logm, rays, unit
from .imu import Imu
from .matchlib import best, cover, verify
from .workers import Pool

cv2.setNumThreads(1)  # before any fork: OpenCV's own thread pool does not survive it and the workers hang
D2 = np.radians
S_GYRO = lambda dt: D2(0.05 + 0.08 * dt)  # soft: 0.13 deg over one second


class Sheet:
    """Run sheet: every step with settings, counts, seconds and status."""

    def __init__(self, out, seed):
        self.p = out / "sheet.json"
        self.d = dict(seed=seed, steps=[])
        self.t = time.time()

    def add(self, step, status="done", **kw):
        n = time.time()
        self.d["steps"].append(dict(step=step, status=status, seconds=round(n - self.t, 1), **kw))
        self.t = n
        self.p.write_text(json.dumps(self.d, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        print(f"[{step}] {status} {self.d['steps'][-1]['seconds']}s", kw, flush=True)


class Run:
    def __init__(self, clip, seed, out):
        self.clip, self.seed, self.out, self.on = clip, seed, out, settings.load(clip)
        out.mkdir(parents=True, exist_ok=True)
        self.log = Sheet(out, seed)
        z = np.load(Path(clip) / "features.npz")
        self.k, self.off, self.xy, self.desc = z["k"], z["off"], z["xy"].copy(), z["desc"]
        self.n = len(self.k)
        self.s = self.k / 24
        self.raw = rays(self.xy.astype(float), 1600)
        self.I = Imu(clip)
        self.ray = self.raw.copy()
        self.M = np.load(Path(clip) / "motion.npz")["M"]
        dur = self.s[-1] + 1
        b = np.arange(int(dur // 5) + 1)
        self.heldblock = np.random.default_rng(777).random(len(b)) < 0.1  # gyro held blocks
        self.heldacc = np.arange(self.n) % 5 == 2
        self.ban = audit.banned(clip)
        self.E = {}
        self.base = np.flatnonzero(self.k % 24 == 0)
        self.sky = np.full(self.off[-1], -1, np.int8)
        for i in self.base:  # 1 sky, 0 not sky, -1 not judged
            if self.on.sky_free_links and depth(clip, int(self.k[i])) is not None:
                self.sky[self.F(i)] = sky.at(sky.skymask(clip, int(self.k[i])), self.raw[self.F(i)])
        self.clear = self.sky != 1

    def F(self, i):
        return slice(self.off[i], self.off[i + 1])

    def u(self, i):
        x = self.desc[self.F(i)].astype(np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)

    def gyro_ok(self, i, j):
        a, b = (np.asarray(x) for x in (self.s[i], self.s[j]))
        return np.array([not self.heldblock[int(p // 5) : int(q // 5) + 1].any() for p, q in zip(np.atleast_1d(a), np.atleast_1d(b))])

    # ---- step 2: timing check
    def sync(self):
        z = np.load(Path(self.clip) / "sync_rot.npz")
        k, V = z["k"], z["R"]
        t0 = self.I.t.copy()
        ms = np.arange(-60, 61, 2.0)
        big = angdeg(V) > 5
        e = []
        for m in ms:
            self.I.t = t0 + m / 1000
            e.append(np.median(angdeg(np.swapaxes(self.I.rel(k, k + 6), 1, 2) @ V)[big]) if big.any() else 9)
        self.I.t = t0
        e = np.array(e)
        best_ = ms[e.argmin()]
        ok = abs(best_) <= 8 and e[30] <= 0.6 and big.sum() >= 10
        self.log.add(
            "2 gyro timing check",
            "done" if ok else "STOPPED",
            best_shift_ms=best_,
            error_at_zero_deg=e[30].round(3),
            turning_intervals=big.sum(),
        )
        return ok

    # ---- motion between frames from flow, 4 Hz steps chained with the gyro
    def flow_motion(self, i, j, gyro=True):
        a, b = self.k[i] // 6, self.k[j] // 6
        m = self.M[a:b]
        if self.k[i] % 6 or self.k[j] % 6:
            return None  # the flow knows quarter seconds only
        if not len(m) or np.isnan(m[:, 3]).any():
            return None
        Rk = expm(m[:, :3]) if not gyro else np.stack([self.I.rel(q * 6, q * 6 + 6) for q in range(a, b)])
        Q = np.eye(3)
        d = np.zeros(3)
        v = m[:, COL.index("speed")]
        v = v if (np.isfinite(v).all()) else np.ones(len(m)) * np.nan
        w = np.where(np.isfinite(v), v, m[:, COL.index("parallax")])
        for q in range(len(m)):
            d = d + Q @ m[q, 3:6] * w[q]
            Q = Q @ Rk[q]
        L_ = np.linalg.norm(d)
        sg = np.sqrt(np.nansum((m[:, COL.index("dirsig")] * w) ** 2)) / max(L_, 1e-9)
        return dict(
            R=Q,
            t=d / max(L_, 1e-9),
            len=L_ if np.isfinite(v).all() else np.nan,
            sig=float(np.clip(sg, 0.7, 60)),
            logsd=float(np.nanmedian(m[:, COL.index("logsd")])) if np.isfinite(v).all() else np.nan,
        )

    # ---- step 4: neighbours
    def neighbour_pairs(self):
        E = [(i, i + 1) for i in range(self.n - 1)]
        pos = {k: i for i, k in enumerate(self.k)}
        for d in (24, 48, 96):
            E += [(pos[k], pos[k + d]) for k in self.k[self.base] if k + d in pos]
        E += [(pos[k], pos[k + 6]) for k in self.k if k % 6 == 0 and k + 6 in pos]  # across the pictures of a fast turn
        return sorted(set(E))

    def one_pair(self, e):
        i, j = e
        g = self.on.gyro and self.gyro_ok(i, j)[0]
        o = self.match_pair(e, g)
        if (
            not self.on.gyro_check_deg
            or not self.on.gyro
            or g
            or o[1] is None
            or angdeg(self.I.rel(self.k[i], self.k[j]).T @ o[1]["R"]) <= self.on.gyro_check_deg
        ):
            return o
        n = self.match_pair(e, True)[1]
        return e, dict(n or {}, gyrocheck=True)  # without "m" if the pair could not be matched again: it is left out

    def odd_turns(self):
        """Without a gyro: neighbours whose turning rate is far from both sides of them, and the turn expected there."""
        i = np.array([a for a in range(self.n - 1) if self.E.get((a, a + 1))])
        dt = self.s[i + 1] - self.s[i]
        w = logm(np.array([self.E[a, a + 1]["R"] for a in i])) / dt[:, None]
        out = {}
        for x in range(1, len(i) - 1):
            if i[x + 1] - i[x - 1] != 2 or dt[x - 1 : x + 2].max() > 0.26:
                continue
            m = (w[x - 1] + w[x + 1]) / 2
            near = np.linalg.norm(w[x - 1] - w[x + 1])
            if np.linalg.norm(w[x] - m) > max(2 * near, D2(ODD)):
                out[int(i[x]), int(i[x]) + 1] = expm(m * dt[x])
        return out

    def match_pair(self, e, g, turn=None):
        i, j = e
        X, Y = self.u(i), self.u(j)
        if len(X) < 12 or len(Y) < 12:
            return e, None
        p, q = self.ray[self.F(i)], self.ray[self.F(j)]
        sd = zlib.crc32(f"{i}-{j}-{self.seed}".encode())
        fm = self.flow_motion(i, j, g) if self.on.flow else None
        R0 = self.I.rel(self.k[i], self.k[j]) if g else (fm["R"] if fm and not self.on.gyro else None)
        if turn is not None:
            R0, fm = turn, None
        if R0 is not None:
            fg = fm is not None and fm["sig"] < 20
            m = best(
                X,
                Y,
                0.88,
                (
                    p,
                    q @ R0.T,
                    fm["t"] if fg else None,
                    12 + 14 * min(self.s[j] - self.s[i], 2),
                    D2(1.0),
                    np.sin(D2(min(2.5 * fm["sig"], 40))) if fg else 0,
                ),
            )
        else:
            m = best(X, Y, 0.8)
        if len(m) < 12:
            return e, None
        v = verify(p[m[:, 0]], q[m[:, 1]], sd, R0=R0 if turn is None else None, rot_deg=0.4)
        if v is None or v["in"].sum() < 12:
            return e, None
        return e, dict(
            m=m[v["in"]],
            R=v["R"],
            t=v["t"],
            n=int(v["in"].sum()),
            sign=v["sign"],
            cells=min(cover(p[m[v["in"], 0]]), cover(q[m[v["in"], 1]])),
            sigt=float(np.degrees(np.sqrt(np.trace(v["cov"][3:, 3:])))),
            guided=R0 is not None,
        )

    def lk(self, e, d):
        """Refine matched points of frame j to frame i with patch Lucas-Kanade in rotation-aligned tangent charts."""
        i, j = e
        m, R = d["m"], d["R"]
        p, q = self.ray[self.F(i)][m[:, 0]], self.ray[self.F(j)][m[:, 1]]
        c = q @ R.T
        h = 6
        st = D2(0.225)
        g = np.arange(-h, h + 1) * st
        gx, gy = [a.ravel() for a in np.meshgrid(g, g)]
        e1 = unit(np.cross(np.array([0, 1.0, 0]) + 1e-3, p))
        e2 = np.cross(p, e1)
        f1 = unit(e1 - (e1 * c).sum(1, keepdims=True) * c)
        f2 = np.cross(c, f1)

        def samp(im, v):
            x = (np.arctan2(v[..., 0], v[..., 2]) / (2 * np.pi) + 0.5) * 1600 - 0.5
            y = (np.arcsin(np.clip(unit(v)[..., 1], -1, 1)) / np.pi + 0.5) * 800 - 0.5
            return cv2.remap(
                im, (x % 1600).astype(np.float32), np.clip(y, 0, 799).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
            ).astype(np.float64)

        A, B = self.img(i), self.img(j)
        T = samp(A, p[:, None] + gx[None, :, None] * e1[:, None] + gy[None, :, None] * e2[:, None])
        n = 2 * h + 1
        Tn = T - T.mean(1, keepdims=True)
        ts = Tn.std(1) + 1e-6
        G = Tn.reshape(-1, n, n)
        dy, dx = np.gradient(G, st, axis=(1, 2))
        dx, dy = dx.reshape(len(p), -1), dy.reshape(len(p), -1)
        H = np.stack(
            [np.stack([(dx * dx).sum(1), (dx * dy).sum(1)], 1), np.stack([(dx * dy).sum(1), (dy * dy).sum(1)], 1)], 1
        ) + 1e-6 * np.eye(2)
        s = np.zeros((len(p), 2))
        for it in range(6):
            J = samp(B, (c[:, None] + (gx[None] + s[:, :1])[..., None] * f1[:, None] + (gy[None] + s[:, 1:])[..., None] * f2[:, None]) @ R)
            J = J - J.mean(1, keepdims=True)
            js = J.std(1) + 1e-6
            er = J * (ts / js)[:, None] - Tn
            s -= np.linalg.solve(H, np.stack([(dx * er).sum(1), (dy * er).sum(1)], 1)[..., None])[..., 0]
        ncc = (J * Tn).mean(1) / js / ts
        ok = (ncc > 0.8) & (np.linalg.norm(s, axis=1) < D2(0.5))
        dv = (s[:, :1] * f1 + s[:, 1:] * f2) @ R
        d["shift"] = np.where(ok[:, None], dv, 0)
        d["lkok"] = ok
        q2 = unit(q + d["shift"])
        f = [epifit(p, z, R, d["t"], scale=D2(0.2), iters=6) for z in (q, q2)]
        d["epi"] = [float(np.degrees(np.median(abs(z["r"])))) for z in f]
        return d

    def img(self, i):
        if not hasattr(self, "_im"):
            self._im = {}
        if i not in self._im:
            if len(self._im) > 12:
                self._im.pop(next(iter(self._im)))
            self._im[i] = grey(self.clip, self.k[i])
        return self._im[i]


RUN = None
ODD = 300.0  # degrees per second between a turn and its neighbours


def _odd(a):
    return RUN.match_pair(a[0], False, a[1])


def _pair(e):
    return RUN.one_pair(e)


def _lk(a):
    cv2.setNumThreads(1)
    return a[0], RUN.lk(*a)


def pmap(f, items, chunk=8):
    with Pool() as P_:
        return P_.map(f, items, chunk)
