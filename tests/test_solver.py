"""The solver on a small made-up walk."""

import numpy as np

from x5splat.path.geom import expm
from x5splat.path.solver import Priors, Tracks, bundle, residuals, triangulate


def test_path_stays_near_its_origin():
    """Nothing holds the position of a path. If the size is put back about the origin, every solve that shrinks the path pushes it further out."""
    g = np.random.default_rng(0)
    n, m = 12, 150
    C0 = np.stack((np.arange(n) * 1.0, np.sin(np.arange(n) / 2), np.zeros(n)), 1)
    X0 = g.normal(size=(m, 3)) * [6, 6, 3] + [n / 2, 8, 0]
    R0 = expm(g.normal(size=(n, 3)) * 0.3)
    ray = np.einsum("nji,pnj->pni", R0, X0[:, None] - C0[None]).reshape(-1, 3)
    T = Tracks(np.arange(m + 1) * n, np.tile(np.arange(n), m), ray / np.linalg.norm(ray, axis=1, keepdims=True), np.full(m * n, 1e-3))
    R, C = R0 @ expm(g.normal(size=(n, 3)) * 0.01), C0 + g.normal(size=C0.shape) * 0.05 + [500, -300, 200]
    step = lambda C: np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))
    size = step(C)
    for _ in range(5):
        X, _, _ = triangulate(T, R, C)
        R, C, X = bundle(T, R, C, X, Priors())
        assert np.abs(C.mean(0)).max() < 1e-9 * size  # the middle of the cameras is the origin
        assert abs(step(C) / size - 1) < 1e-9  # the size is kept
        assert np.degrees(residuals(T, R, C, X)).max() < 0.01  # cameras and points moved together
    a, b = C - C.mean(0), C0 - C0.mean(0)
    u, s, v = np.linalg.svd(b.T @ a)
    assert np.abs(s.sum() / (a**2).sum() * a @ (u @ v).T - b).max() < 1e-3
