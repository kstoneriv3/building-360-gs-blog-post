import numpy as np
import pytest

from x5splat.path.audit import draw
from x5splat.path.score import confirmed, second_look, verdict


def test_a_tenth_to_a_fifth_of_the_return_pairs_is_kept_back():
    g = np.random.default_rng(0)
    for seed in range(20):
        sizes = g.integers(1, 200, 30)
        label = np.repeat(np.arange(30), sizes)
        first = np.concatenate([100 * i + g.uniform(0, 19, n) for i, n in enumerate(sizes)])
        kept, piece = draw(np.stack([first, first + 5000], 1), label, 0.2, 0.1, seed)
        assert 0.1 <= kept.mean() <= 0.2
        assert all(len(set(kept[piece == p])) == 1 for p in set(piece))


def test_one_long_episode_is_cut_into_shorter_pieces():
    first = np.arange(0, 60, 0.5)  # one street walked twice, a minute long: pieces of 20 s are a third each
    kept, _ = draw(np.stack([first, first + 300], 1), np.zeros(len(first), int), 0.2, 0.1, 0)
    assert 0.1 <= kept.mean() <= 0.2


def test_a_handful_of_pairs_keeps_none_back():
    kept, _ = draw(np.array([[1.0, 50.0], [1.5, 50.5]]), np.zeros(2, int), 0.2, 0.1, 0)
    assert not kept.any()


class Still:
    """A camera that never turns."""

    from_pictures = False

    def rel(self, a, b):
        return np.eye(3)


def test_pairs_confirm_each_other_and_look_alikes_do_not():
    first = np.arange(0, 40, 2.0)
    sec = np.stack([first, first + 300], 1)
    rows = np.zeros((len(sec), 11))
    g = np.random.default_rng(0)
    rows[:, 4:7] = np.radians(g.normal(0, 0.1, (len(sec), 3)))
    rows[::4, 4:7] = np.radians([3.0, 0, 0])  # every fourth is a look-alike: its turn is off by 3 degrees
    sure = confirmed(sec, rows, np.ones(len(sec), bool), Still())
    assert not sure[::4].any() and sure[[5, 6, 7, 9, 10, 11]].all()


def walk(n=60, false=60):
    """Confirmed pairs over a walk of 300 s, which fit, and others, which do not."""
    a = np.linspace(0, 140, n)
    s = np.concatenate([np.stack([a, 300 - a], 1), np.stack([np.linspace(0, 100, false), np.linspace(150, 290, false)], 1)])
    return s, np.arange(n + false) < n, np.arange(n + false) < n


def test_the_second_look_needs_pairs_that_fit_at_every_moment():
    s, sure, good = walk()
    assert second_look(s, sure, good)["fits"]
    bad = good.copy()
    bad[:9] = False  # 15% of the confirmed pairs
    assert not second_look(s, sure, bad)["fits"]
    s, sure, good = walk(100)
    good[:5] = False  # only 5%, but all that span the first seconds
    look = second_look(s, sure, good)
    assert look["good"] == 0.95 and look["worst_moment"] < 0.9 and not look["fits"]
    s, sure, good = walk(9)
    assert not second_look(s, sure, good)["fits"]  # too few


@pytest.mark.parametrize(
    "more, says",
    [
        ({}, "warning"),
        (dict(jumps=1), "fail"),
        (dict(check="fail"), "fail"),
        (dict(cannot_pass="x"), "fail"),
        (dict(breaks=[["4:47 to 4:48", None, 90, 2]]), "fail"),
    ],
)
def test_the_second_look_is_a_warning_at_best_and_never_hides_a_fault(tmp_path, more, says):
    (tmp_path / "refused_masks.json").write_text('{"flag": false}')
    q = dict(held_returns=dict(pairs=422, good=0.47), cannot_pass=None, jumps=0, check="pass", check_problems=["broken"], reversals=[])
    q["second_look"] = dict(pairs=86, good=0.98, worst_moment=0.97, fits=True)
    r = verdict(tmp_path, {**q, **more}, 0)
    assert r["verdict"] == says and r["reasons"]
    if more:
        assert any("only 47% of 422" in w and "at least" in w for w in r["reasons"])
    assert verdict(tmp_path, {**q, "second_look": dict(q["second_look"], fits=False)}, 0)["verdict"] == "fail"
