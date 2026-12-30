import numpy as np

from x5splat.path.audit import draw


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
