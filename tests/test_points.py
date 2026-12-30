"""Thinning of start points: the memory-saving form picks the same points as the plain definition."""

import itertools

import numpy as np
import torch

from x5splat.splat import points


def plain(X, r, rank, taken=None):
    lev, keep, have = (2 * torch.log2(r)).round(), [], taken
    for l in sorted(lev.unique().tolist()):
        i, size, best = torch.where(lev == l)[0], 2 ** (l / 2), {}
        full = set() if have is None else set(points.code(torch.floor(have / size).long()).tolist())
        for j, c in zip(i.tolist(), points.code(torch.floor(X[i] / size).long()).tolist()):
            if c not in best or rank[j] < rank[best[c]]:
                best[c] = j
        i = torch.tensor([best[c] for c in sorted(best) if c not in full], dtype=torch.long)
        keep.append(i)
        have = X[i] if have is None else torch.cat((have, X[i]))
    return torch.cat(keep)


def test_same_points(monkeypatch):
    g = torch.Generator().manual_seed(0)
    X, r, rank = (
        torch.rand((4000, 3), generator=g) * 4,
        0.1 + torch.rand(4000, generator=g),
        torch.randint(0, 5, (4000,), generator=g).float(),
    )
    for part, taken in itertools.product((10**9, 300), (None, X[:50] + 0.01, X[:0])):
        monkeypatch.setattr(points, "PART", part)
        assert torch.equal(points.first(X, r, rank, taken), plain(X, r, rank, taken))


def test_many_kept_points_are_sorted_in_parts(monkeypatch):
    """Few new points in a level, but many kept before: these must be split too."""
    g = torch.Generator().manual_seed(1)
    X, rank = torch.rand((6000, 3), generator=g) * 9, torch.zeros(6000)
    r = torch.full((6000,), 0.1)
    r[-20:] = 3.0
    want, biggest, sort = plain(X, r, rank), [0], torch.Tensor.sort
    monkeypatch.setattr(points, "PART", 500)
    monkeypatch.setattr(torch.Tensor, "sort", lambda a, *k, **o: (biggest.__setitem__(0, max(biggest[0], len(a))), sort(a, *k, **o))[1])
    assert torch.equal(points.first(X, r, rank), want)
    assert biggest[0] < 1500


def test_never_more_points_than_fit(monkeypatch):
    monkeypatch.setattr(points, "D", "cpu")
    g = np.random.default_rng(0)
    x = np.concatenate(
        (g.random((20000, 2)) * 20, g.random((20000, 1)) * 0.01, np.zeros((20000, 3)), g.integers(3, 9, (20000, 1)), np.ones((20000, 1))), 1
    ).astype("f")
    free, few = points.thinned(x, 0.1, 10**9), points.thinned(x, 0.1, 3000)
    assert len(few) <= 3000 < len(free)
    seen = {tuple(p) for p in x[:, :3]}
    assert all(tuple(p) in seen for p in few[:, :3])
