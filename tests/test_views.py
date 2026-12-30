"""The third check picture is taken from a free place: never through a wall."""

import numpy as np

from x5splat.splat.export import aside

POSE = np.eye(4)
POSE[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # camera looks along world x, up is z


def room(right, left, up):
    """Distances around a camera in a box, its walls that far away."""
    h, w = 200, 400
    lo, la = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, (np.arange(h) + 0.5) / h * np.pi - np.pi / 2
    ray = (
        np.stack((np.cos(la)[:, None] * np.sin(lo), np.repeat(np.sin(la)[:, None], w, 1), np.cos(la)[:, None] * np.cos(lo)), -1)
        @ POSE[:3, :3].T
    )
    x, y, z = np.moveaxis(ray, -1, 0)
    return np.minimum.reduce([20 / abs(x), np.where(y < 0, right, left) / abs(y).clip(1e-6), np.where(z > 0, up, 1.5) / abs(z).clip(1e-6)])


def test_goes_where_there_is_room():
    for box, name in (((9, 0.3, 0.4), "right"), ((0.3, 9, 0.4), "left"), ((0.3, 0.4, 9), "up")):
        shift, side, far = aside(room(*box), POSE, 0.0, 1.0)
        assert side == name and far == 1.0


def test_stops_before_a_wall():
    shift, side, far = aside(room(0.8, 0.4, 0.3), POSE, 0.0, 1.0)
    assert side == "right" and 0.35 < far <= 0.41 and np.allclose(shift, [0, -far, 0])


def test_sky_is_free():
    assert aside(np.full((200, 400), np.inf), POSE, 0.0, 1.0)[2] == 1.0
