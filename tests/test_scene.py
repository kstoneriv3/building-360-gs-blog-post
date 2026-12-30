"""From the camera poses to the input of the splat, on a small made-up walk."""

import json

import cv2
import numpy as np
import pytest

from x5splat import settings
from x5splat.splat import scene

LOST = 7  # a photo that no point supports


def walk(tmp_path, shift=(0, 0, 0), stray=0):
    """The walk moved by `shift`; `stray` moves only its last camera."""
    work, path, out = tmp_path / "work", tmp_path / "path", tmp_path / "scene"
    for d in ("f4", "masks", "people_splat", "depth"):
        (work / d).mkdir(parents=True)
    path.mkdir()
    settings.save(work, settings.Settings(fitted_depth=False))
    n, r = 20, np.random.default_rng(0)
    k, C = np.arange(n) * 24, np.stack((np.arange(n) * 1.0, np.zeros(n), np.zeros(n)), 1)
    X = r.normal(size=(300, 3)) * [8, 3, 8] + [n / 2, 0, 0]
    X = X[np.linalg.norm(X[:, None] - C[None], axis=2).min(1) > 1]
    R = np.repeat(np.eye(3)[None], n, 0)
    R[LOST] = np.diag([-1, 1, -1])  # turned the wrong way round, as nothing holds it
    cams = np.array([i for i in range(n) if i != LOST])
    b = X[:, None] - C[cams][None]
    placed = np.arange(n) != LOST
    C[-1] += [0, 0, stray]
    np.savez(path / "extra_points.npz", xyz=X[:20] + [0, 0.5, 0] + shift, rgb=np.full((20, 3), 0.5))
    np.savez(
        path / "model.npz",
        k=k,
        R=R,
        C=C + shift,
        placed=placed,
        X=X + shift,
        off=np.arange(len(X) + 1) * len(cams),
        cam=np.tile(cams, len(X)),
        b=(b / np.linalg.norm(b, axis=2, keepdims=True)).reshape(-1, 3),
    )
    np.save(work / "down.npy", np.tile([0.0, 1, 0], (n * 24, 1)))
    (work / "refused_masks.json").write_text(json.dumps({"refused": [], "missing": []}))
    white = np.full((800, 1600), 255, np.uint8)
    cv2.imwrite(str(work / "seam.png"), white)
    for t in k:
        name = f"frame_{t:08d}.jpg"
        cv2.imwrite(str(work / "f4" / name), np.dstack([white // 2] * 3))
        for d in ("masks", "people_splat"):
            cv2.imwrite(str(work / d / f"{name}.png"), white)
        np.savez(work / "depth" / f"{name}.npz", radial=np.full((400, 800), 5, np.float16), uncertainty=np.zeros((400, 800), np.float16))
    scene.run(work, path, out)
    return np.load(path / "model.npz"), np.load(out / "scene.npz"), json.loads((out / "note.json").read_text())


def test_photo_without_points_is_left_out(tmp_path):
    """The solver gives it a position all the same, but it must not reach the splat."""
    _, z, note = walk(tmp_path)
    assert LOST * 24 not in z["ticks"] and len(z["ticks"]) == 19
    assert note["left out, position without support"] == [LOST * 24]
    assert abs(np.median(np.linalg.norm(np.diff(z["poses"][:LOST, :3, 3], axis=0), axis=1)) - scene.STEP) < 1e-5
    assert (z["poses"][0, :3, :3] @ [0, 1, 0])[2] < -0.999  # gravity points to -z


def test_path_far_from_its_origin_gives_the_same_scene(tmp_path):
    """A solver may leave a path anywhere. In 32 bits, 100,000 units away, positions would be rounded to steps of 0.008."""
    _, a, _ = walk(tmp_path / "near")
    m, b, _ = walk(tmp_path / "far", (1e5, -1e5, 1e5))
    for name in ("ticks", "held"):
        assert (a[name] == b[name]).all()
    for name in ("poses", "means", "sizes", "rgb"):
        assert a[name].shape == b[name].shape and np.abs(a[name] - b[name]).max() < 1e-6, name
    use = np.isin(m["k"], b["ticks"])  # the way back from the splat to the path is kept
    assert np.abs(b["scale"] * (m["C"][use] - b["origin"]) @ b["turn"].T - b["poses"][:, :3, 3]).max() < 1e-6


@pytest.mark.parametrize("stray", [1e5, np.nan])
def test_camera_far_from_the_others_stops(tmp_path, stray):
    with pytest.raises(SystemExit, match="from the middle of the path"):
        walk(tmp_path, stray=stray)
