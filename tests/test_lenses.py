"""The two lenses at their own places: in the path, in the scene and in the drawing."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from x5splat.path import lenses as path_lenses
from x5splat.path import run, solver
from x5splat.path.geom import epipolar, expm
from x5splat.splat import lenses, points

AXIS = np.array([0.01, -0.02, 1.0]) / np.linalg.norm([0.01, -0.02, 1.0])


def walk(seed=0, n=12, m=200):
    """A walk of metres past near points, each seen by the lens on its side."""
    g = np.random.default_rng(seed)
    C = np.stack((np.arange(n) * 1.2, 0.3 * np.sin(np.arange(n) / 2), np.zeros(n)), 1)
    C -= C.mean(0)
    X = g.uniform([-8, 1, -2], [8, 4, 2], (m, 3))
    R = expm(g.normal(size=(n, 3)))
    v = np.einsum("nji,pnj->pni", R, X[:, None] - C[None]).reshape(-1, 3)
    v -= np.where(v @ AXIS > 0, 0.016, -0.016)[:, None] * AXIS
    ray = v / np.linalg.norm(v, axis=1, keepdims=True)
    return R, C, solver.Tracks(np.arange(m + 1) * n, np.tile(np.arange(n), m), ray, np.full(m * n, 1e-3)), ray


@pytest.fixture
def two(monkeypatch):
    monkeypatch.setattr(solver, "LENS", path_lenses.beside(AXIS, 0.032))
    monkeypatch.setattr(solver, "HOLD", None)


def solve(T, R, C):
    for _ in range(4):
        X, _, _ = solver.triangulate(T, R, C)
        R, C, X = solver.bundle(T, R, C, X, solver.Priors())
    return R, C, X


def shape(C, C0):
    a, b = C - C.mean(0), C0 - C0.mean(0)
    u, s, v = np.linalg.svd(b.T @ a)
    return np.abs(s.sum() / (a**2).sum() * a @ (u @ v).T - b).max()


def test_solver_finds_the_path_only_with_both_lenses(two, monkeypatch):
    R, C, T, _ = walk()
    length = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
    solver.HOLD = np.linalg.norm(np.diff(C, axis=0), axis=1)
    g = np.random.default_rng(1)
    start = R @ expm(g.normal(size=(len(C), 3)) * 0.005), C + g.normal(size=C.shape) * 0.02
    r2, c2, X = solve(T, *start)
    assert (
        np.quantile(np.degrees(solver.residuals(T, r2, c2, X)), 0.95) < 0.003 and shape(c2, C) < 3e-3
    )  # not all: a ray right between the lenses may be given to the wrong one. The mask hides that strip in real photos
    assert abs(np.linalg.norm(np.diff(c2, axis=0), axis=1).sum() / length - 1) < 1e-3  # still in metres
    monkeypatch.setattr(solver, "LENS", None)
    solver.HOLD = None
    r1, c1, X = solve(T, *start)
    assert np.degrees(np.median(solver.residuals(T, r1, c1, X))) > 0.02


def test_loose_photos_cannot_take_up_the_size(monkeypatch):
    """Steps of 1 m. One photo has no place (its steps do not count), one loosely tied photo swings far out, and the rest is 7% too small."""
    C = np.stack((np.arange(40.0), np.zeros(40), np.zeros(40)), 1)
    hold = np.ones(39)
    hold[19:21] = 0
    monkeypatch.setattr(solver, "HOLD", hold)
    assert abs(solver.held(C)[0]) < 1e-6
    C *= 0.93
    C[20] += 500
    C[2] += [0, 9, 0]
    e, u = solver.held(C)
    assert e < 0 and not u.reshape(40, 6)[20].any()
    for i in (2, 10, 39):
        D = C.copy()
        D[i, 0] += 1e-6
        assert np.isclose((solver.held(D)[0] - e) / 1e-6, u.reshape(40, 6)[i, 3], rtol=1e-3, atol=1e-2)


def test_rays_of_one_point_meet(two):
    R, C, T, ray = walk()
    a, b = ray.reshape(-1, len(C), 3)[:, 2], ray.reshape(-1, len(C), 3)[:, 7]
    assert np.quantile(np.degrees(epipolar(a, b, R[2], R[7], C[2], C[7], solver.LENS)), 0.95) < 1e-4
    assert np.degrees(np.median(epipolar(a, b, R[2], R[7], C[2], C[7]))) > 0.01


def test_finished_path_says_whether_it_has_two_centres(tmp_path):
    np.savez(tmp_path / "model.npz", k=np.arange(3))
    assert path_lenses.of_model(tmp_path, tmp_path) is None
    np.savez(tmp_path / "model.npz", k=np.arange(3), lens_m=0.032, lens_axis=AXIS)
    assert np.allclose(path_lenses.of_model(tmp_path, tmp_path)(np.stack((AXIS, -AXIS))), [0.016 * AXIS, -0.016 * AXIS])


@pytest.mark.parametrize("units, jumps, grown, used", [(None, 0, 1, False), (1.0, 0, 1, True), (1.0, 1, 1, False), (1.0, 0, 0.93, False)])
def test_lens_step_is_left_out_or_taken_back(monkeypatch, tmp_path, units, jumps, grown, used):
    """No size from the accelerometer, or a worse path: the path with one centre is delivered."""
    monkeypatch.setattr(solver, "LENS", None)
    monkeypatch.setattr(solver, "HOLD", None)
    said, C = [], np.arange(9.0).reshape(3, 3)
    r = SimpleNamespace(
        clip=tmp_path,
        out=tmp_path,
        flag=[],
        k=np.arange(3) * 24,
        on=SimpleNamespace(lens_distance_mm=32.0),
        log=SimpleNamespace(add=lambda *a, **k: said.append(a[1])),
    )
    (tmp_path / "recording.json").write_text('{"lens_axis": [0, 0, 1]}')
    monkeypatch.setattr(run.metres, "per_unit", lambda *a: dict(units_per_metre=units))
    monkeypatch.setattr(run, "smooth_solve", lambda r, e, R, C, *a: (R, C * grown + 1, "U", "X", []))
    monkeypatch.setattr(run, "internal_check", lambda *a: (dict(jumps=jumps, reversals=0), np.ones(3, bool), False))
    got = run.two_lenses(r, [], np.eye(3)[None].repeat(3, 0), C, "u", "x", dict(jumps=0, reversals=0), np.ones(3, bool), False)
    assert (got[2] == "U") == used == (solver.LENS is not None) == (tmp_path / "one_centre.npz").exists()
    assert said[-1] == ("done" if used else "NOT USED" if units is None else "TAKEN BACK")


def test_a_ray_from_a_photo_comes_back_to_its_pixel(monkeypatch):
    monkeypatch.setattr(points, "D", "cpu")
    R, C, _, _ = walk()
    p, step = np.eye(4), torch.from_numpy(0.016 * AXIS)
    p[:3, :3], p[:3, 3] = R[3], C[3]
    p, ray = torch.from_numpy(p), points.rays(200).double()
    ray = ray[(ray @ step).abs() > 0.016 * 0.02]  # not right between the lenses, where the mask hides the picture
    X = points.origin(p, ray, step) + 2 * ray @ p[:3, :3].T
    g, L, _ = points.seen(p, X, step)
    assert torch.allclose(L, torch.full_like(L, 2.0)) and torch.allclose(g, points.grid(ray)[0], atol=1e-9)
    assert (points.seen(p, X)[0] - g).abs().max() > 1e-4  # with one centre it lands elsewhere
    assert points.origin(p, ray) is not None and torch.equal(points.origin(p, ray), p[:3, 3])


def test_halves_make_a_whole_photo():
    pair, W = lenses.Pair(torch.tensor([0.0, 0, 0.1])), 64
    half = pair.half(W)
    assert (half[0] ^ half[1]).all() and half[0][:, W // 4 : 3 * W // 4].all()  # the front lens has the middle of the panorama
    poses, mask = torch.eye(4)[None].repeat(2, 1, 1), torch.ones((2, W // 2, W), dtype=torch.bool)
    views, tiles = pair.views(poses, mask)
    assert views[:, 2, 3].tolist() == pytest.approx([0.1, -0.1, 0.1, -0.1]) and tiles.shape == (4, 2, 4)
    q = torch.arange(4.0)[:, None, None, None].expand(4, W // 2, W, 3)
    j = pair.join(q)
    assert (j[1][half[0]] == 2).all() and (j[1][half[1]] == 3).all()
