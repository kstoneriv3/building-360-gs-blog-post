"""Extra start points for the splat. Tracks that met a picture twice are built again from neighbour links of up to 4 s, with the cameras fixed, and kept only
if at least two depth maps agree with their distance within a factor of 2. They never change or judge the path."""

import sqlite3
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..camera.sfm_io import frame_of, read_views
from .data import depth, picture
from .geom import rays
from .solver import Tracks, residuals, triangulate


def save(f, xyz, rgb):
    np.savez_compressed(f / "extra_points.npz", xyz=xyz, rgb=rgb)
    print("extra start points", len(xyz), flush=True)


def build(clip, folder, tick=frame_of):
    """tick: number of a photo from its name in images.bin."""
    f = Path(folder)
    z = np.load(f / "model.npz")
    k, R_, C_ = z["k"], z["R"], z["C"]
    s = k / 24
    off = np.load(Path(clip) / "features.npz")["off"]
    N = off[-1]
    ray = np.zeros((N, 3))
    ray[:, 2] = 1
    pl_ = z["placed"]
    LG = np.log
    for a, w in read_views(f).items():
        i = np.searchsorted(k, tick(a))
        ray[off[i] : off[i + 1]] = rays(w.xy - 0.5, 1600)
    E = {
        (p // 2147483647 - 1, p % 2147483647 - 1): np.frombuffer(d, np.uint32).reshape(n, 2).astype(int)
        for p, n, d in sqlite3.connect(f"file:{f / 'matches.db'}?mode=ro&immutable=1", uri=True).execute(
            "select pair_id,rows,data from two_view_geometries"
        )
    }

    def tr(E, use=None):
        A = np.concatenate([off[i] + m[:, 0] for (i, j), m in E.items()])
        B = np.concatenate([off[j] + m[:, 1] for (i, j), m in E.items()])
        if use is not None:
            g = use[A] & use[B]
            A, B = A[g], B[g]
        L = connected_components(coo_matrix((np.ones(len(A), np.int8), (A, B)), (N, N)), False)[1]
        x = np.unique(np.r_[A, B])
        im = np.searchsorted(off, x, side="right") - 1
        o = np.lexsort((im, L[x]))
        x, im = x[o], im[o]
        l = L[x]
        bad = np.zeros(N, bool)
        bad[np.unique(l[1:][(l[1:] == l[:-1]) & (im[1:] == im[:-1])])] = True
        return x, im, l, bad

    x, im, l, bad = tr(E)
    use = np.zeros(N, bool)
    use[x[bad[l]]] = True
    use[z["feat"]] = False
    x, im, l, b2 = tr({e: m for e, m in E.items() if s[e[1]] - s[e[0]] <= 4.01}, use)
    g = ~b2[l]
    x, im, l = x[g], im[g], l[g]
    c = np.unique(l, return_inverse=True, return_counts=True)
    g = c[2][c[1]] >= 3
    x, im, l = x[g], im[g], l[g]
    T = Tracks(np.r_[0, np.cumsum(np.unique(l, return_counts=True)[1])], im, ray[x], np.full(len(x), np.radians(0.05)), x)
    X, a, e = triangulate(T, R_, C_)
    rs = np.degrees(residuals(T, R_, C_, X))
    U, gp, _ = T.subset((rs < 0.5) & (a[T.pt()] > 1) & pl_[im], 3)
    X, a, e = triangulate(U, R_, C_)
    rs = np.degrees(residuals(U, R_, C_, X))
    U, gp, _ = U.subset((rs < 0.5) & (a[U.pt()] > 1), 3)
    X = X[gp]
    now = np.zeros(N, bool)
    now[z["feat"]] = True
    assert not now[U.feat].any()

    def pix(v):
        return np.stack(
            [(np.arctan2(v[:, 0], v[:, 2]) / (2 * np.pi) + 0.5) * 1600, (np.arcsin(np.clip(v[:, 1], -1, 1)) / np.pi + 0.5) * 800], 1
        )

    npt = np.repeat(np.arange(len(z["X"])), np.diff(z["off"]))
    upt = U.pt()
    P = []
    col = np.zeros((U.n, 3), np.uint8)
    first = U.off[:-1]
    for i in np.unique(U.cam[first]):
        q = U.cam[first] == i
        m = cv2.imread(picture(clip, k[i]))
        p = pix(ray[U.feat[first[q]]]).astype(int)
        col[q] = m[np.clip(p[:, 1], 0, 799), p[:, 0] % 1600, ::-1]
    for i in np.flatnonzero((k % 24 == 0) & pl_):
        q = np.flatnonzero(z["cam"] == i)
        if len(q) < 30:
            continue
        d = depth(clip, int(k[i]))
        if d is None:
            continue

        def lr(Y):
            v = Y - C_[i]
            r = np.linalg.norm(v, axis=1)
            p = pix(v / r[:, None] @ R_[i]) / 2
            y = d[0][np.clip(p[:, 1].astype(int), 0, 399), p[:, 0].astype(int) % 800]
            return LG(np.where(y > 0, r / np.where(y > 0, y, 1), np.nan))

        b = lr(z["X"][npt[q]])
        c = np.nanmedian(b)
        g = np.flatnonzero(U.cam == i)
        if len(g):
            P.append(np.stack([upt[g], lr(X[upt[g]]) - c], 1))
    if not P:
        return save(f, np.zeros((0, 3)), np.zeros((0, 3), np.uint8))
    P = np.concatenate(P)
    P = P[np.isfinite(P[:, 1])]
    P = P[np.argsort(P[:, 0], kind="stable")]
    pid = P[:, 0].astype(int)
    cnt = np.bincount(pid, minlength=U.n)
    cut = np.r_[0, np.cumsum(cnt)]
    med = lambda y: np.median(y) if len(y) else np.nan
    m = np.array([med(P[cut[i] : cut[i + 1], 1]) for i in range(U.n)])
    why = np.where(cnt < 2, 1, np.where(abs(m) >= LG(2), 2, 0))
    keep = why == 0
    save(f, X[keep], col[keep])
