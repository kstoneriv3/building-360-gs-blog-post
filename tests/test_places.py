"""The explanation of a broken path: right time, people hidden, and no influence on the verdict."""

import json

import cv2
import numpy as np
import pytest

from x5splat import command, places

SCORE = dict(
    verdict="fail",
    reasons=["walk: broken at 1 place: 0:04 to 0:05"],
    breaks=[["0:04 to 0:05", None, 267, 13]],
    break_ticks=[[96, 120]],
    held_returns=dict(pairs=1811, good=0.964),
    placed_1hz=0.9993,
)


@pytest.fixture
def out(tmp_path):
    """Ten seconds of a dark room with a bright red person, who must not be seen. The camera lies on its side."""
    work = tmp_path / "work"
    for d in ("f4", "people", "people_splat"):
        (work / d).mkdir(parents=True)
    np.save(work / "down.npy", np.tile([1.0, 0, 0], (240, 1)))
    for s in range(10):
        im, m = np.full((800, 1600, 3), 40, np.uint8), np.full((800, 1600), 255, np.uint8)
        im[300:500, 1500:], im[300:500, :100] = (0, 0, 255), (0, 0, 255)  # over the seam of the panorama
        m[310:490, 1510:], m[310:490, :90] = 0, 0  # the mask is a little too small
        cv2.imwrite(str(work / f"f4/frame_{s * 24:08d}.jpg"), im)
        cv2.imwrite(str(work / f"people/frame_{s * 24:08d}.jpg.png"), m)
        cv2.imwrite(str(work / f"people_splat/frame_{s * 24:08d}.jpg.png"), np.full_like(m, 255))
    return tmp_path


def result():
    return dict(
        result="fail", reasons=list(SCORE["reasons"]), recording="walk.insv", switches={}, stages=[], path=json.loads(json.dumps(SCORE))
    )


def test_place_is_shown_with_people_hidden(out, capsys):
    assert command.finish(out, result()) == 1
    r, page, said = json.loads((out / "result.json").read_text()), (out / "result.html").read_text(), capsys.readouterr().out
    for text in (page, said):
        assert "0:04 to 0:05" in text and "only 13 of them fit" in text and "96% of 1811" in text
    assert "before you share" in page and 'src="places/01.jpg"' in page
    im = cv2.imread(str(out / r["broken"]["places"][0]["picture"])).astype(int)
    assert im.shape == (3 * 400, 2 * 800, 3)  # 0:02 to 0:07
    assert not ((im[..., 2] > 150) & (im[..., :2].max(-1) < 90)).any()  # nothing of the person
    assert (abs(im - 128).max(-1) < 12).mean() > 0.02  # but the grey in their place


@pytest.mark.parametrize("verdict,code", [("fail", 1), ("warning", 0), ("pass", 0)])
@pytest.mark.parametrize("fault", [None, "no gravity"])
def test_verdict_stays(out, verdict, code, fault):
    if fault:
        (out / "work/down.npy").unlink()
    r = result() | dict(result=verdict)
    assert command.finish(out, r) == code
    kept = json.loads((out / "result.json").read_text())
    assert kept["result"] == verdict and kept["reasons"] == SCORE["reasons"] and kept["path"] == SCORE


def test_photo_without_mask_is_not_shown(out):
    for f in (out / "work/people").iterdir():
        f.unlink()
    places.explain(out, SCORE)
    im = cv2.imread(str(out / "places/01.jpg")).astype(int)
    assert not ((im[..., 2] > 150) & (im[..., :2].max(-1) < 90)).any()


def test_sound_path_has_no_places_and_old_pictures_go(out):
    places.explain(out, SCORE)
    assert places.explain(out, SCORE | dict(breaks=[], break_ticks=[])) is None and not (out / "places").exists()


def test_level_photo():
    """Down in the camera is at the bottom of the level photo."""
    for down in ([1.0, 0, 0], [0.0, 1, 0], [0.2, -0.9, 0.3], [0.0, 0, 1]):
        x, y = places.upright(np.array(down))
        lon, lat = (x[-1] - 0.5) * 2 * np.pi, (y[-1] - 0.5) * np.pi
        d = np.stack((np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)), -1)
        assert (d @ (np.array(down) / np.linalg.norm(down))).min() > 0.999
