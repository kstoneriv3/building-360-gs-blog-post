from types import SimpleNamespace

import numpy as np

from x5splat.path.geom import expm
from x5splat.path.loops import slipped


class Still:
    """A camera that never turns."""

    from_pictures = False

    def rel(self, a, b):
        return np.eye(3)


def links(bad, n=40):
    """n links, one per second, out and back. Those in `bad` are turned by 5 degrees."""
    k = np.arange(400) * 24
    g = np.random.default_rng(0)
    E = {(i, i + 300): dict(R=expm(np.radians(g.normal(0, 0.2, 3) + (np.array([0, 5.0, 0]) if i in bad else 0)))) for i in range(n)}
    return SimpleNamespace(k=k, E=E, I=Still())


def test_a_link_that_its_neighbours_contradict_is_left_out():
    r = links({10, 25})
    assert slipped(r, set(r.E)) == ({(10, 310), (25, 325)}, 2)


def test_a_whole_place_that_agrees_with_itself_stays():
    r = links(set(range(40)))  # all turned in the same way: that is for the path and its check, not for this test
    assert slipped(r, set(r.E)) == (set(), 0)


def test_many_are_no_slips():
    r = links(set(range(0, 40, 3)))
    out, n = slipped(r, set(r.E))
    assert not out and n > 8
