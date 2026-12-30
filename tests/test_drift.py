"""A walk of four rounds whose size grows on the way, as in a chain of neighbours: the start must come back to the true path, with some wrong links too."""

from types import SimpleNamespace

import numpy as np

from x5splat.path.drift import without_drift


def made(wrong=0, drift=0.004, noise=0.01):
    g = np.random.default_rng(1)
    n, per = 120, 60
    a = np.linspace(0, 8 * np.pi, n)
    C = np.stack([10 * np.cos(a), 6 * np.sin(a), 0 * a], 1)
    R = np.repeat(np.eye(3)[None], n, 0)
    grow = np.exp(np.cumsum(g.normal(drift, noise, n - 1)))  # in the end about 1.6 times too large
    drifted = np.concatenate([np.zeros((1, 3)), np.cumsum(np.diff(C, axis=0) * grow[:, None], 0)])
    size = np.r_[grow, grow[-1]]
    off = np.arange(n + 1) * per * 12
    rays, points = np.zeros((off[-1], 3)), np.full((off[-1], 3), np.nan)
    E = {(i, i + 1): dict(n=300) for i in range(n - 1)}
    returns, used = [], np.zeros(n, int)
    for i in range(0, n - 30, 3):
        for j in (i + 30, i + 60):
            if j >= n:
                continue
            X = C[i] + g.normal(size=(per, 3)) * [8, 8, 3]
            m = np.stack([used[i] * per + np.arange(per), used[j] * per + np.arange(per)], 1)
            used[[i, j]] += 1
            for k, f in ((i, off[i] + m[:, 0]), (j, off[j] + m[:, 1])):
                v = X - C[k]
                rays[f] = v / np.linalg.norm(v, axis=1, keepdims=True)
                points[f] = drifted[k] + v * size[k]
            E[i, j] = dict(R=np.eye(3), m=m, n=per)
            returns.append((i, j))
    for i, j in returns[:: len(returns) // wrong] if wrong else ():
        f = off[i] + E[i, j]["m"][:, 0]
        points[f] = drifted[i] + 3 * (points[f] - drifted[i]) + [30, 0, 0]
    r = SimpleNamespace(n=n, E=E, off=off, ray=rays, log=SimpleNamespace(add=lambda *a, **k: None))
    return r, R, C, drifted, returns, points


def add_look_alikes(r, C, points, bay):
    """Many false links that agree with each other: the photos around i + 60 seem to stand one bay from photo i. Returns the points and the links."""
    g = np.random.default_rng(2)
    per, links = 60, []
    for i, j in ((i, i + 60 + d) for i in range(20, 40) for d in range(-2, 3)):
        if (i, j) in r.E:
            continue
        X = C[i] + g.normal(size=(per, 3)) * [8, 8, 3]
        first = len(points)
        for seen_from, at in ((C[i], C[i]), (C[i] + bay, C[j])):
            v = X - seen_from
            r.ray = np.concatenate([r.ray, v / np.linalg.norm(v, axis=1, keepdims=True)])
            points = np.concatenate([points, at + v])
        m = first + np.arange(per)
        r.E[i, j] = dict(R=np.eye(3), m=np.stack([m - r.off[i], m + per - r.off[j]], 1), n=per)
        links.append((i, j))
    return points, links


def far(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    s = (A * B).sum() / (A * A).sum()
    return np.linalg.norm(s * A - B, axis=1).max()


def test_the_drift_is_taken_out():
    for wrong in (0, 6):
        r, R, C, drifted, returns, points = made(wrong)
        assert far(drifted, C) > 2
        assert far(without_drift(r, R, drifted, R, returns, points), C) < 0.2


def test_without_usable_links_the_chain_stays():
    r, R, C, drifted, returns, points = made()
    assert without_drift(r, R, drifted, R, returns, points * np.nan) is drifted


def test_false_links_that_agree_do_not_tear_the_chain():
    r, R, C, chain, returns, points = made(drift=0, noise=0)
    points, false = add_look_alikes(r, chain, points, np.array([12.0, 0, 0]))
    new = without_drift(r, R, chain, R, returns[::4] + false, points)
    step = np.linalg.norm(np.diff(new, axis=0), axis=1) / np.linalg.norm(np.diff(C, axis=0), axis=1)
    assert step.max() < 1.3 * np.median(step)
