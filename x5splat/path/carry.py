"""Carry one-per-second masks and depth to the 4 Hz frames with gyro rotation and flow; measure agreement on held anchors.
Working grid 160x80 cells of the 640x320 flow image. Writes carried.npz: keep (frames x 80 x 160 bool), depth (float16)."""

import sys
from pathlib import Path

import cv2
import numpy as np

from .data import depth, keep_mask, require_depth
from .geom import rays
from .imu import Imu

W0 = 640
cells = np.stack(np.meshgrid(np.arange(160) * 4 + 2.0, np.arange(80) * 4 + 2.0), -1)
RAY = rays(cells, W0)


def to_xy(v, w=W0):
    return np.stack(
        [
            (np.arctan2(v[..., 0], v[..., 2]) / (2 * np.pi) + 0.5) * w - 0.5,
            (np.arcsin(np.clip(v[..., 1], -1, 1)) / np.pi + 0.5) * w / 2 - 0.5,
        ],
        -1,
    )


def grid_sample(a, xy, nearest=False):
    """Sample a cell map (80x160[,c]) at 640-pixel positions, wrapping in longitude."""
    g = (xy - 2) / 4
    pad = np.concatenate([a[:, -2:], a, a[:, :2]], 1).astype(np.float32)
    return cv2.remap(
        pad,
        ((g[..., 0] % 160) + 2).astype(np.float32),
        np.clip(g[..., 1], 0, 79).astype(np.float32),
        cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
    )


class Flow:
    def __init__(self, clip):
        self.f = np.load(Path(clip) / "flow4.npy", mmap_mode="r")
        self.n = len(self.f) + 1

    def step(self, i, j):
        d = self.f[min(i, j), 0 if j > i else 1].astype(np.float32) / 32
        return d

    def chain(self, i, j):
        """640-pixel position in 4 Hz frame j of every cell of frame i."""
        xy = cells.copy()
        s = 1 if j > i else -1
        for k in range(i, j, s):
            xy = xy + grid_sample(self.step(k, k + s), xy)
        return xy


def cells_keep(clip, k):
    m = keep_mask(clip, k)
    if m is None:
        return None
    return cv2.resize(m.astype(np.float32), (160, 80), interpolation=cv2.INTER_AREA) > 0.5


def carry(i, anchors, F, imu, mode="flow"):
    """Keep mask at 4 Hz frame i from {anchor index: keep}. Camera-fixed part: dropped in all anchors. Moving part: brought by flow or gyro."""
    drop = np.logical_and.reduce([~m for m in anchors.values()])
    for a, m in anchors.items():
        if mode == "copy":
            drop |= ~m
            continue
        xy = F.chain(i, a) if mode == "flow" else to_xy(RAY @ imu.rel(a * 6, i * 6).T)  # rays of i seen in a
        static = np.logical_and.reduce([~q for q in anchors.values()])
        moved = grid_sample((~m & ~static).astype(np.float32), xy) > 0.5
        drop |= moved
    return ~drop


def carry_depth(i, a, da, F):
    return grid_sample(da, F.chain(i, a), nearest=True)


def run(clip):
    require_depth(clip)
    F = Flow(clip)
    I = Imu(clip)
    n = F.n
    A = {k // 6: m for k in range(0, n * 6, 24) if (m := cells_keep(clip, k)) is not None}
    area = np.cos((np.arange(80) + 0.5) / 80 * np.pi - np.pi / 2)[:, None] * np.ones((80, 160))
    score = {m: [] for m in (("copy", "flow") if I.from_pictures else ("copy", "gyro", "flow"))}
    for i in sorted(A):  # leave the direct mask out, predict from 1 s away on both sides
        if i - 4 in A and i + 4 in A:
            N = {i - 4: A[i - 4], i + 4: A[i + 4]}
            st = ~N[i - 4] & ~N[i + 4]
            for m in score:
                k = carry(i, N, F, I, m)
                d, e = ~k, ~A[i]
                mv = ~st
                score[m].append(
                    (
                        (area * (d & e)).sum() / (area * (d | e)).sum(),
                        (area * (d & e)).sum() / max((area * e).sum(), 1e-9),
                        (area * (d & e & mv)).sum(),
                        (area * (e & mv)).sum(),
                        (area * (d & mv)).sum(),
                        (k == A[i]).mean(),
                    )
                )
    print("carried mask against direct mask,", len(score["flow"]), "frames, anchors 1 s away on both sides (real use: at most 0.5 s)")
    for m, s in score.items():
        s = np.array(s)
        print(
            f"  {m:5s} IoU median {np.median(s[:, 0]):.3f} p10 {np.percentile(s[:, 0], 10):.3f}; masked area recovered {np.median(s[:, 1]):.3f}; moving part: recall {s[:, 2].sum() / s[:, 3].sum():.3f} precision {s[:, 2].sum() / s[:, 4].sum():.3f}; cells equal {s[:, 5].mean():.3f}",
            flush=True,
        )
    keep = np.zeros((n, 80, 160), bool)
    dep = np.full((n, 80, 160), np.nan, np.float16)
    src = {}
    far = []
    for i in range(n):
        if i in A:
            keep[i] = A[i]
        else:
            lo = next((a for a in range(i // 4 * 4, max(i - 13, -1), -4) if a in A), None)
            hi = next(
                (a for a in range(i // 4 * 4 + 4, i + 13, 4) if a in A), None
            )  # normally at most 1 s away; up to 3 s where direct masks are missing
            N = {a: A[a] for a in (lo, hi) if a is not None}
            far.append(i) if N and min(abs(a - i) for a in N) > 3 else None
            if N:
                keep[i] = carry(i, N, F, I)
        a = min((i // 4 * 4, i // 4 * 4 + 4), key=lambda a: abs(a - i))
        for a in (a, i // 4 * 4):
            if a not in src:
                src[a] = depth(clip, a * 6)
            if src[a] is not None:
                z, sd = src[a]
                z = np.where((z > 0) & np.isfinite(z) & (sd < 0.25), z, np.nan)
                z = z[2::5, 2::5].astype(np.float32)
                z = np.where(np.isfinite(z), z, 0)
                z = z if a == i else carry_depth(i, a, z, F)
                dep[i] = np.where(z > 0, z, np.nan)
                break
        for b in list(src):
            if b < i - 8:
                del src[b]
    np.savez_compressed(Path(clip) / "carried.npz", keep=keep, depth=dep)
    print(
        "frames with a mask",
        keep.any((1, 2)).sum(),
        "with depth",
        np.isfinite(dep).any((1, 2)).sum(),
        "of",
        n,
        "; mask carried more than 0.75 s for frames at",
        [round(x / 4, 2) for x in far],
    )


if __name__ == "__main__":
    run(sys.argv[1])
