"""Points made on the card: the parts that run without one, and what happens where they cannot be made."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from x5splat import features, settings, spherical_sift
from x5splat.path import frames


def test_the_copies_are_unchanged():
    """The source is the separate package spherical-sift. Whoever changes these files there copies them here, with their new checksums."""
    folder = Path(spherical_sift.__file__).parent
    known = {
        "core.py": "4f6dac648c2230d5",
        "cuda.py": "7a847b52ea95390a",
        "cuda.cu": "5379afd21008e95e",
        "native.py": "c8c3232f27575b3f",
        "native.cpp": "3bbe22b0551039e3",
    }
    assert {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()[:16] for name in known} == known


def test_the_processor_finds_the_same_points_in_a_turned_panorama():
    g = np.random.default_rng(0)
    a = cv2.resize(g.integers(0, 255, (100, 200), np.uint8), (1600, 800), interpolation=cv2.INTER_CUBIC)
    a[:, -100:] = a[:, :100] = 128
    find, mask = features.get(features.SPHERE_CPU), np.full((800, 1600), 255, np.uint8)
    mask[:, 1400:] = 0
    xy, d = find(a, 300, mask)
    assert xy.shape == (300, 2) and np.allclose((d**2).sum(1), 1, atol=1e-3) and xy[:, 0].max() <= 1399.5
    xy2, d2 = find(np.roll(a, 400, 1), 300, np.roll(mask, 400, 1))
    assert np.allclose((xy2[:, 0] - xy[:, 0]) % 1600, 400, atol=0.01) and np.allclose(d, d2, atol=0.02)


def test_without_a_card_the_points_of_the_processor_are_made(monkeypatch, capsys, tmp_path):
    def broken():
        raise SystemExit("nvcc is needed once\nmore")

    monkeypatch.setattr(features, "sphere", broken)
    monkeypatch.setattr(frames, "inputs", lambda a: (None, None))
    assert frames.on_card(tmp_path, np.arange(3), settings.Settings(descriptor=features.SPHERE)) is None
    out = capsys.readouterr().out
    assert out.startswith("WARNING") and "slower: nvcc is needed once" in out and "more" not in out


def test_a_walk_without_the_card_is_finished_and_says_so(monkeypatch, capsys, tmp_path):
    """The whole stage: the points of the processor are found, and the file names their kind."""

    def broken():
        raise RuntimeError("out of memory")

    picture = np.random.default_rng(0).integers(0, 255, (800, 1600), np.uint8)
    monkeypatch.setattr(features, "sphere", broken)
    monkeypatch.setattr(frames, "inputs", lambda a: (picture, np.full((800, 1600), 255, np.uint8)))
    monkeypatch.setattr(frames, "select", lambda clip: (np.array([0, 24]), [0, 0]))
    settings.save(tmp_path, settings.Settings(features_per_picture=50))
    frames.run(tmp_path)
    z = np.load(tmp_path / "features.npz")
    assert str(z["descriptor"]) == features.SPHERE_CPU and z["off"].tolist() == [0, 50, 100]
    assert "WARNING: spherical SIFT could not run" in capsys.readouterr().out


def test_only_this_switch_moves_the_stage_to_the_card(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from x5splat import command

    seen = []

    def ran(line, stdout, **_):
        seen.append("x5splat.gpu.watched" in line)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(command.subprocess, "run", ran)
    stage = next(s for s in command.PATH if s.name == "features")
    for k, name in enumerate((features.SPHERE_CPU, features.SPHERE)):
        r = command.Run(tmp_path / str(k), settings.Settings(descriptor=name), dict(fingerprint="1", unit={}))
        r.keys["motion"] = "x"
        r.stage(stage)
    assert seen == [False, True]
