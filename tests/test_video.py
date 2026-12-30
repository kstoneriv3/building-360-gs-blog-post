"""Stitched 360-degree videos: any frame rate, honest words about what cannot be checked."""

import json
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from x5splat import clock
from x5splat.camera import pictures
from x5splat.camera.video import seam_keep
from x5splat.path import imu, no_sensors
from x5splat.path.geom import angdeg, expm, vecdeg


def film(path, rate, seconds=3, size=(640, 320)):
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=rate)
        s.width, s.height, s.pix_fmt = *size, "yuv420p"
        for i in range(int(seconds * rate)):
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.full((size[1], size[0], 3), 40 + i, np.uint8), format="rgb24")))
        c.mux(s.encode())


@pytest.mark.parametrize("rate", [Fraction(30000, 1001), Fraction(12), Fraction(25)])
def test_every_frame_rate_gives_the_same_clock(tmp_path, rate):
    film(tmp_path / "a.mp4", rate)
    r = pictures.describe(tmp_path / "a.mp4", tmp_path / "work")
    assert r["video"] and abs(r["ticks"] / 24 - 3) < 0.15
    (tmp_path / "work/f4").mkdir()
    pictures.piece((str(tmp_path / "work"), ["f4"], 0, r["ticks"], 1))
    names = sorted(p.name for p in (tmp_path / "work/f4").iterdir())
    assert names == [f"frame_{k:08d}.jpg" for k in range(0, r["ticks"], 6)]
    seen = [cv2.imread(str(tmp_path / "work/f4" / n)).mean() for n in names]
    want = [clock.frame_of_tick(k, rate) for k in range(0, r["ticks"], 6)]
    assert abs(np.polyfit(want, seen, 1)[0] - 1) < 0.1


def test_a_flat_video_is_refused(tmp_path):
    film(tmp_path / "a.mp4", Fraction(24), size=(640, 360))
    with pytest.raises(SystemExit, match="twice as wide as high"):
        pictures.describe(tmp_path / "a.mp4", tmp_path / "work")


def test_stitching_edges_are_hidden_only_on_request(tmp_path):
    assert seam_keep(0.0).mean() > 0.999
    m = seam_keep(3.0)
    assert not m[400, 400] and not m[400, 1200] and m[400, 800] and 0.02 < 1 - m.mean() < 0.15


def test_turns_from_pictures(tmp_path):
    (tmp_path / "recording.json").write_text(json.dumps(dict(video=True, ticks=49)))
    M = np.zeros((8, 16))
    M[:, 1] = np.radians(10)
    M[:, 9] = 2000
    M[3] = np.nan
    np.savez(tmp_path / "motion.npz", M=M)
    I = imu.Imu(tmp_path)
    assert I.from_pictures and I.unknown.tolist() == [False] * 3 + [True] + [False] * 4
    assert I.sure(np.array([0, 0, 20]), np.array([18, 20, 22])).tolist() == [True, False, False]
    assert abs(angdeg(I.rel(0, 12)) - 20) < 1e-6 and abs(angdeg(I.rel(np.array([0]), np.array([3])))[0] - 5) < 1e-6
    assert "0:00.8" in no_sensors.report(I, np.array([0, 24]), I.rel(np.array([0, 0]), np.array([0, 24])), np.eye(3)[:2])[1][-1]


def test_up_of_a_video():
    a = np.linspace(0, 6, 200)
    C = np.stack([10 * np.cos(a), 0.1 * np.sin(9 * a), 10 * np.sin(a)], 1)
    level = expm(np.outer(a, [0, 1.0, 0]))
    up, how, _ = no_sensors.vertical(level, C)
    assert how == "video" and vecdeg(up, np.array([0, -1.0, 0])) < 1
    tilted = level @ expm(np.array([0.6, 0, 0]))
    up, how, _ = no_sensors.vertical(tilted, C)
    assert how == "walk" and vecdeg(up, np.array([0, -1.0, 0])) < 2
    assert no_sensors.vertical(tilted, np.random.default_rng(0).normal(size=(200, 3)))[1] == "guess"
