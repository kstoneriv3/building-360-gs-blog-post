"""A kept-back pair is left out only if its turn differs from the pairs around it within some seconds. The path is not asked, so a wrong path cannot cause it."""

from types import SimpleNamespace

import numpy as np

from x5splat.path.geom import expm, logm
from x5splat.path.score import left_out, turned_alone


def made():
    g = np.random.default_rng(0)
    turns = np.array([expm(v) for v in np.cumsum(g.normal(0, 0.02, (2400, 3)), 0)]).reshape(-1, 3, 3)  # camera to world, for every tick
    sec = np.array([(a, a + 40) for a in range(0, 40, 2)] + [(a, a + 42) for a in range(0, 40, 2)], float)
    k = (sec * 24).astype(int)
    rows = np.zeros((len(sec), 11))
    for r, (i, j) in zip(rows, k):
        r[4:7] = logm(turns[i].T @ turns[j] @ expm(g.normal(0, 0.005, 3)))
    return sec, rows, SimpleNamespace(from_pictures=False, rel=lambda i, j: turns[i].T @ turns[j])


def test_only_the_pair_that_differs_is_left_out():
    sec, rows, gyro = made()
    assert not turned_alone(sec, rows, gyro).any()
    rows[7, 4:7] = logm(expm(rows[7, 4:7]) @ expm(np.array([0, 0.09, 0])))  # 5 degrees
    assert np.flatnonzero(turned_alone(sec, rows, gyro)).tolist() == [7]


def test_the_test_cannot_become_empty():
    sec, rows, gyro = made()
    held = np.arange(len(sec)) % 2 == 0
    for r in rows[::3]:  # a third of the pairs is off, each in its own way
        r[4:7] = logm(expm(r[4:7]) @ expm(np.random.default_rng(int(r[4] * 1e6) % 1000).normal(0, 0.5, 3)))
    alone, out_of_line = left_out(sec, rows, held, gyro)
    assert out_of_line > 0.2 * held.sum() and not alone.any()


def test_too_few_around_to_judge():
    sec, rows, gyro = made()
    rows[1, 4:7] = 1
    assert not turned_alone(sec[:3], rows[:3], gyro).any()
