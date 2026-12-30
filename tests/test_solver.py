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


def test_many_threads_add_the_same_numbers_into_one_matrix():
    """Two solves of one problem, with one thread and with eight."""
    import ctypes

    from x5splat.path.solver import L, P

    g = np.random.default_rng(3)
    n, m = 40, 6000
    C = np.stack((np.arange(n) * 1.0, np.sin(np.arange(n) / 4), np.zeros(n)), 1)
    R, X = expm(g.normal(size=(n, 3)) * 0.3), g.normal(size=(m, 3)) * [20, 6, 3] + [n / 2, 12, 0]
    cam = np.sort(np.argsort(g.random((m, n)), 1)[:, :10], 1).ravel().astype(np.int32)
    v = np.einsum("kji,kj->ki", R[cam], np.repeat(X, 10, 0) - C[cam]) + g.normal(size=(10 * m, 3)) * 0.01
    b, off, sg = v / np.linalg.norm(v, axis=1, keepdims=True), np.arange(m + 1, dtype=np.int64) * 10, np.full(10 * m, 1e-3)
    openmp, out = ctypes.CDLL("libgomp.so.1"), []
    usual = openmp.omp_get_max_threads()
    L.set_offsets(None, P(b))
    try:
        for threads in (1, 8):
            openmp.omp_set_num_threads(threads)
            S, h = np.zeros((6 * n, 6 * n)), np.zeros(6 * n)
            L.build(n, m, P(off), P(cam), P(b), P(sg), P(R), P(C), P(X), ctypes.c_double(2.0), ctypes.c_double(1e-3), P(S), P(h))
            out.append((S, h))
    finally:
        openmp.omp_set_num_threads(usual)
    for one, many in zip(*out):
        assert np.abs(one).max() > 0 and np.abs(one - many).max() < 1e-11 * np.abs(one).max()
