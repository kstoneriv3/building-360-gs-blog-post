"""Direction, weak speed and uncertainty for every 0.25 s from flow, static mask, gyro and depth. Writes motion.npz."""

import sys
import time
from pathlib import Path

import numpy as np

from .carry import RAY, W0, Flow, cells, grid_sample
from .geom import angdeg, epifit, logm, ranges, rays, unit, vecdeg
from .imu import Imu


def steady_turn(p, q, w, tries=200, near=np.radians(1.5)):
    """Rotation that most of the flow agrees with, without a gyro: every try is made from two rays."""
    g = np.random.default_rng(0)
    a, b = g.choice(len(p), (2, tries), p=w / w.sum())
    f = lambda x: np.stack([(u := unit(x[a])), (v := unit(np.cross(x[a], x[b]) + 1e-12)), np.cross(u, v)], -1)
    s = g.choice(len(p), min(len(p), 1500), replace=False)
    R = f(p) @ np.swapaxes(f(q), 1, 2)
    hit = (np.linalg.norm(np.einsum("nij,kj->nki", R, q[s]) - p[s], axis=2) < near) @ w[s]
    R0 = R[hit.argmax()]
    for _ in range(5):
        c = w * (np.linalg.norm(q @ R0.T - p, axis=1) < 2 * near)
        u, _, v = np.linalg.svd((p * c[:, None]).T @ q)
        R0 = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return R0


def fit_pair(i, F, K, Z, I, rot_sigma=np.radians(0.1), use_gyro=True, use_depth=True):
    fw, bw = F.step(i, i + 1), F.step(i + 1, i)
    xy = cells + fw
    back = xy + grid_sample(bw, xy)
    fb = np.degrees(np.linalg.norm((back - cells) * [1, 1], axis=-1) * 2 * np.pi / W0)
    lat = np.cos(np.pi * (cells[..., 1] + 0.5) / 320 - np.pi / 2)
    ok = K[i] & (grid_sample(K[i + 1].astype(np.float32), xy) > 0.5) & (fb < 1.0) & (lat > 0.2)
    if ok.sum() < 300:
        return None
    p, q = RAY[ok], rays(xy[ok], W0)
    w = lat[ok] / (1 + (fb[ok] / 0.3) ** 2)
    R0 = I.rel(i * 6, i * 6 + 6)
    if not use_gyro:
        R0 = steady_turn(p, q, w)
    f = epifit(p, q, R0, w0=w, rot_sigma=rot_sigma if use_gyro else None)
    # independent halves of the sphere give an honest direction error (flow errors are correlated, so the covariance is too small)
    side = RAY[ok][:, 0] * RAY[ok][:, 2] > 0
    h = [epifit(p[s], q[s], f["R"], f["t"], w[s], np.radians(0.05), iters=6)["t"] for s in (side, ~side)]
    dirsig = max(vecdeg(h[0], h[1]) / 2, np.degrees(np.sqrt(np.trace(f["cov"][3:, 3:]))))
    par = np.degrees(np.median(np.linalg.norm(p - q @ f["R"].T, axis=1)))
    s = ssd = np.nan
    ns = 0
    if use_depth:
        z1, _ = ranges(p, q, f["R"], f["t"])
        d = Z[i][ok].astype(np.float32)
        g = np.isfinite(z1) & np.isfinite(d) & (f["w"] > 0.3 * w)
        if g.sum() > 100:
            l = np.log(d[g] / z1[g])
            m = np.median(l)
            ns = int(g.sum())
            s = np.exp(m)
            ssd = 1.48 * np.median(abs(l - m))
    return np.r_[
        logm(f["R"]), f["t"], dirsig, f["sign"], np.degrees(f["scale"]), f["n"], par, s, ssd, ns, angdeg(I.rel(i * 6, i * 6 + 6).T @ f["R"])
    ]


COL = "wx wy wz tx ty tz dirsig sign resid n parallax speed logsd nspeed gyrodiff".split()


def run(clip):
    F = Flow(clip)
    I = Imu(clip)
    c = np.load(Path(clip) / "carried.npz")
    K, Z = c["keep"], c["depth"]
    M = np.full((F.n - 1, len(COL)), np.nan)
    t = time.time()
    for i in range(F.n - 1):
        r = fit_pair(i, F, K, Z, I, use_gyro=not I.from_pictures)
        if r is not None:
            M[i] = r
    if I.from_pictures:
        M[:, COL.index("gyrodiff")] = np.nan  # there is no gyro to differ from
    np.savez(Path(clip) / "motion.npz", M=M, col=COL)
    g = np.isfinite(M[:, 3])
    print("pairs", len(M), "fitted", g.sum(), round(time.time() - t, 1), "s")
    for c in ("dirsig", "resid", "parallax", "sign", "logsd") + (() if I.from_pictures else ("gyrodiff",)):
        print("  ", c, np.nanpercentile(M[:, COL.index(c)], [10, 50, 90]).round(3))


if __name__ == "__main__":
    run(sys.argv[1])
