"""Where the sky is in a picture: large areas for which the depth network gives no distance."""

import cv2
import numpy as np

from .data import depth


def skymask(clip, k):
    d = depth(clip, k)
    if d is None:
        return np.zeros((400, 800), bool)
    m = (~np.isfinite(d[0]) | (d[0] <= 0)).astype(np.uint8)
    n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    m = np.isin(l, [q for q in range(1, n) if st[q, 4] > 0.003 * m.size]).astype(np.uint8)
    return cv2.erode(np.pad(m, ((1, 1), (0, 0)), mode="edge"), np.ones((3, 3), np.uint8))[1:-1] > 0


def at(m, v):
    h, w = m.shape
    return m[
        ((np.arcsin(np.clip(v[:, 1], -1, 1)) / np.pi + 0.5) * h).astype(int).clip(0, h - 1),
        ((np.arctan2(v[:, 0], v[:, 2]) / (2 * np.pi) + 0.5) * w).astype(int) % w,
    ]
