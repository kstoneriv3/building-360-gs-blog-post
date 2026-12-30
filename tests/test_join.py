"""Joining walks: the placement of one walk in another, the limits of the check, and what the command refuses."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from x5splat import command
from x5splat.camera import pictures
from x5splat.path import join, join_check
from x5splat.path.geom import expm

TRUE = 1.7, 0.8, np.array([5.0, -3, 0.4])  # size, heading, shift of the second walk in the first


def pair(wrong=0, lean=0.0):
    """Two made-up walks that see the same points, and links between them. The first `wrong` links tie together points that are not the same."""
    g, n, m = np.random.default_rng(1), 40, 30
    X = g.normal(size=(n, m, 3)) * [8, 8, 3]
    A = SimpleNamespace(
        s=np.arange(n) * 30.0,
        C=np.stack((np.arange(n) * 1.0, np.zeros(n), np.zeros(n)), 1),
        R=np.repeat(np.eye(3)[None], n, 0),
        LM=X.reshape(-1, 3),
        off=np.arange(n + 1) * m,
        open=np.zeros((n * m, 3, 3)),
        step=1.0,
    )
    back = join.inverse(TRUE)
    B = SimpleNamespace(
        **{**vars(A), "C": join.put(back, A.C), "R": np.repeat(join.heading(back[1])[None], n, 0), "LM": join.put(back, A.LM)}
    )
    tilt = expm(np.radians([[lean, 0, 0]]))[0]
    links = [
        dict(
            i=i,
            j=(i + 7) % n if i < wrong else i,
            m=np.stack((np.arange(m),) * 2, 1),
            R=tilt @ A.R[i].T @ B.R[i] if i >= wrong else expm(np.radians([[25.0, 0, 0]]))[0],
            n=m,
        )
        for i in range(n)
    ]
    return A, B, links


def test_placement_is_found_among_wrong_links():
    A, B, links = pair(wrong=12)
    o = join.place_pair(A, B, links)
    assert o["agree"] == 28 and o["against"] == 12 and o["rival"] < join.LEAST_LINKS
    assert abs(o["T"][0] / TRUE[0] - 1) < 1e-5 and abs(o["T"][1] - TRUE[1]) < 1e-5 and np.abs(o["T"][2] - TRUE[2]).max() < 1e-4
    assert o["lean"] < 1e-3  # the wrong links lean by 25 degrees and do not count


def far_view():
    """The two walks with most links in one far view, whose points the second walk has a quarter too near."""
    A, B, links = pair()
    far = np.repeat(np.arange(40) < 24, 30)
    A.LM[far] = A.C[0] + [30.0, 0, 0] + 0.2 * A.LM[far]
    B.LM = join.put(join.inverse(TRUE), A.LM)
    view = B.LM - np.repeat(B.C, 30, 0)
    B.LM[far] -= 0.25 * view[far]
    along = view / np.linalg.norm(view, axis=1, keepdims=True)
    known = 1e5 * far[:, None, None] * along[:, :, None] * along[:, None]  # hardly known along the view, well known across it
    return A, B, links, known


def test_far_points_do_not_hide_the_right_place():
    A, B, links, known = far_view()
    assert join.place_pair(A, B, links)["agree"] < 40  # taken for well measured, they are against it
    B.open = known
    o = join.place_pair(A, B, links)
    assert o["agree"] == 40 and o["rival"] == 0 and abs(o["T"][0] / TRUE[0] - 1) < 0.01


def test_far_points_still_speak_by_direction():
    A, B, links, known = far_view()
    B.open = known
    B.LM[: 24 * 30] += [0, 0, 5.0]  # the far view stands 5 units higher than in the first walk
    assert join.place_pair(A, B, links)["agree"] == 16


def test_what_photos_leave_open():
    X = np.array([[0, 0, 10.0], [0, 0, 100.0]])
    C = np.array([[0, 0, 0], [1.0, 0, 0], [0.5, 0, 0]])
    two = join.left_open(C, X, np.array([0, 2, 4]), np.array([0, 1, 0, 1]))
    side, along = np.sqrt(two[:, 0, 0]), np.sqrt(two[:, 2, 2])
    assert np.allclose(along / side, 200**0.5 * np.array([1, 10]), rtol=0.01)  # ten times as far: ten times less certain along the view
    three = join.left_open(C, X[:1], np.array([0, 3]), np.array([0, 1, 2]))
    assert three[0, 2, 2] >= two[0, 2, 2]  # a photo in the middle adds no certainty


def test_lean_is_measured():
    A, B, links = pair(lean=2.0)
    o = join.place_pair(A, B, links)
    assert abs(o["lean"] - 2) < 1e-3
    bad, _ = judge(leans={(1, 2): o["lean"]})
    assert len(bad) == 1 and "lean" in bad[0]


def test_walks_without_a_clear_place_stay_out():
    T = 1.0, 0.0, np.zeros(3)
    good, none, doubtful = dict(agree=50, rival=2, T=T), dict(agree=3, rival=0, T=T), dict(agree=50, rival=20, T=T)
    assert set(join.tree({(0, 1): good, (0, 2): none, (1, 2): none}, 3)) == {0, 1}
    assert set(join.tree({(0, 1): doubtful}, 2)) == {0}
    assert set(join.tree({(0, 1): none, (0, 2): good, (1, 2): good}, 3)) == {0, 1, 2}


def test_placements_chain():
    x = np.random.default_rng(0).normal(size=(5, 3))
    S = 0.6, -2.0, np.array([1.0, 2, 3])
    assert np.allclose(join.put(join.chain(S, TRUE), x), join.put(S, join.put(TRUE, x)))
    assert np.allclose(join.put(join.inverse(TRUE), join.put(TRUE, x)), x)


def test_every_photo_has_its_own_tick():
    start = join.offsets([2401, 100, 24])
    assert start[0] == 0 and all(a % 24 == 0 for a in start)
    assert start[1] >= 2401 + 240 and start[2] >= start[1] + 100 + 240
    assert join.frame_of(join.photo_name(1, 48)) == 48


# ---------------------------------------------------------------- the check
def judge(fit=100, miss=0, bends=(0.01, 0.02), most=0.1, leans=None, jumps=(0, 0), left_out=()):
    held = np.array(
        [[0, 1, 80, 0.1]] * fit + [[0, 1, 80, 2.0]] * miss + [[0, 1, 40, 9.0]] * 50, float
    )  # places with few matches do not count
    return join_check.judge(
        held,
        np.array([0, 1]),
        [np.array([b] * 9 + [max(b, most)]) for b in bends],
        {(1, 2): 0.4} if leans is None else leans,
        jumps,
        left_out,
    )


def test_good_join_passes():
    assert judge() == ([], [])
    assert judge(90, 10) == ([], [])


@pytest.mark.parametrize(
    "wrong, word",
    [
        (dict(fit=89, miss=11), "kept-back"),
        (dict(fit=0), "kept back"),
        (dict(bends=(0.01, 0.31)), "bends walk 2"),
        (dict(most=1.01), "bends walk 1"),
        (dict(leans={(1, 2): 1.01}), "lean"),
        (dict(leans={(1, 2): float("nan")}), "lean"),
        (dict(jumps=(0, 1)), "walk 2 jumps"),
        (dict(left_out=(2,)), "walk 2 could not be placed"),
    ],
)
def test_each_limit_refuses(wrong, word):
    assert any(word in b for b in judge(**wrong)[0])


def test_few_tests_are_a_warning():
    bad, warn = judge(fit=5)
    assert not bad and len(warn) == 2 and all("hardly tested" in w for w in warn)


def test_a_hardly_tested_walk_does_not_hide_among_others():
    held = np.array([[0, 1, 80, 0.1]] * 500 + [[1, 2, 80, 0.1]] * 9)
    bad, warn = join_check.judge(held, np.arange(3), [np.full(9, 0.01)] * 3, {}, (0, 0, 0))
    assert not bad and len(warn) == 1 and "walk 3 is hardly tested: only 9" in warn[0]


def test_the_need_grows_with_the_threads():
    assert 11.8 < join.memory(2654, 7.962e6, 4) < 12.5  # the most measured was 11.8
    assert join.memory(6097, 18.291e6, 4) > 50
    assert join.memory(6097, 18.291e6, 1) < 20


def test_too_little_memory_is_said_before_the_solve(tmp_path, capsys):
    W = []
    for n in range(2):  # together 2,654 photos: 6.0 GB with one thread, 10.1 with three, 12.1 with four
        (tmp_path / str(n)).mkdir()
        np.savez(tmp_path / str(n) / "features.npz", off=np.arange(1328) * 3000)
        W.append(dict(work=str(tmp_path / str(n))))
    (tmp_path / "walks.json").write_text(json.dumps(W))
    info = tmp_path / "meminfo"

    def fit(free):
        info.write_text(f"MemTotal: {32 * 2**20} kB\nMemAvailable: {int(free * 1e9 / 1024)} kB\n")
        return join.threads_that_fit(tmp_path, 4, info)

    assert fit(13) == 4 and not capsys.readouterr().out
    assert fit(11) == 3 and "3 instead of 4 threads" in capsys.readouterr().out
    assert fit(7) == 1
    with pytest.raises(SystemExit, match="needs about 6 GB of main memory. This computer has 34 GB, of which 5 are free"):
        fit(5)


# ---------------------------------------------------------------- the command
def command_line(tmp_path, monkeypatch, *more, refused=(), walk="pass", joined="pass", video=False, same=False):
    """The command on two videos, with stages that only write what the next one needs. Returns the exit code, the result and the stages that ran."""
    out, ran = tmp_path / "out", []

    def describe(recording, work, calibration):
        work.mkdir(parents=True, exist_ok=True)
        return dict(ticks=2400, fps="24", fingerprint="1" if same else str(recording), unit={}, **(dict(video=True) if video else {}))

    def stage(line, **_):
        i = next(i for i, a in enumerate(line) if a.startswith("x5splat.") and a != "x5splat.gpu.watched")
        name, args = line[i].removeprefix("x5splat."), line[i + 1 :]
        home = next(p for p in (out / "walk1", out / "walk2", out) if str(p) in args[0])
        ran.append((home.name, name, args[1] if name == "path.join" else ""))
        for s in command.PATH + command.JOIN + command.SPLAT:
            if s.module == name and (name not in ("path.join", "splat.points") or s.args[1] == args[1] or s.args[-1] == args[-1]):
                for m in s.makes:
                    (home / m).parent.mkdir(parents=True, exist_ok=True)
                    (home / m).write_text("{}") if (home / m).suffix else (home / m).mkdir(exist_ok=True)
        if name == "splat.export":
            (home / "splat/score.json").write_text("{}")
        if name in ("path.score", "path.join_check"):
            v = walk if name == "path.score" else joined
            (home / "path/score.json").write_text(json.dumps(dict(verdict=v, reasons=[] if v == "pass" else [f"{name} says {v}"])))
        if name == "path.join" and args[1] == "place":
            (home / "work/placed.json").write_text(json.dumps(dict(refused=list(refused))))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pictures, "describe", describe)
    monkeypatch.setattr(command.subprocess, "run", stage)
    monkeypatch.setattr(command.sys, "argv", ["x5splat", "run", "a.insv", "b.insv", str(out), *more])
    for name in ("X5SPLAT_GPU_PREFIX", "X5SPLAT_CPU_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as e:
        command.main()
    result = out / "result.json"
    return e.value.code, json.loads(result.read_text()) if result.exists() else None, ran


def test_two_videos_become_one_splat(tmp_path, monkeypatch):
    code, r, ran = command_line(tmp_path, monkeypatch)
    assert code == 0 and r["result"] == "pass"
    assert [n for h, n, _ in ran if h == "out"] == ["path.join"] * 3 + [
        "path.join_check",
        "splat.scene",
        "splat.points",
        "splat.points",
        "splat.train",
        "splat.export",
    ]
    assert all(sum(h == w for h, _, _ in ran) == len(command.PATH) for w in ("walk1", "walk2"))
    for home in ("out/walk1", "out/walk2", "out"):  # all of them with one lens centre
        assert json.loads((tmp_path / home / "work/settings.json").read_text())["lens_distance_mm"] == 0


def test_doubt_in_a_walk_stays_in_the_result(tmp_path, monkeypatch):
    code, r, _ = command_line(tmp_path, monkeypatch, "--until", "path", walk="warning")
    assert code == 0 and r["result"] == "warning" and [w[:6] for w in r["reasons"]] == ["walk 1", "walk 2"]


@pytest.mark.parametrize(
    "how, last",
    [
        (dict(walk="fail"), "path.score"),
        (dict(refused=["walk 2 could not be placed"]), "path.join"),
        (dict(joined="fail"), "path.join_check"),
    ],
)
def test_no_splat_of_a_refused_join(tmp_path, monkeypatch, how, last):
    code, r, ran = command_line(tmp_path, monkeypatch, **how)
    assert code == 1 and r["result"] == "fail" and r["reasons"] and ran[-1][1] == last


@pytest.mark.parametrize("how, word", [(dict(video=True), "insv"), (dict(same=True), "twice")])
def test_videos_that_cannot_be_joined(tmp_path, monkeypatch, how, word):
    code, r, ran = command_line(tmp_path, monkeypatch, **how)
    assert word in code and r is None and not ran


def test_a_folder_holds_one_kind_of_result(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "recording.json").write_text("{}")
    command.claim(tmp_path)
    with pytest.raises(SystemExit, match="one walk"):
        command.claim(tmp_path, joined=True)
    (work / "recording.json").rename(work / "walks.json")
    with pytest.raises(SystemExit, match="joined walks"):
        command.claim(tmp_path)


def test_joined_folder_keeps_the_photos_apart(tmp_path):
    """The stages of the splat read it like the folder of one walk."""
    white, W = np.full((8, 16), 255, np.uint8), []
    for n in range(2):
        w = tmp_path / f"walk{n + 1}"
        for d in ("f4", "masks", "depth"):
            (w / d).mkdir(parents=True)
        for t in (0, 24):
            (w / "f4" / f"frame_{t:08d}.jpg").write_text(f"photo {n} {t}")
            (w / "masks" / f"frame_{t:08d}.jpg.png").write_text("")
        np.save(w / "down.npy", np.tile([0.0, 1, n], (30, 1)))
        (w / "refused_masks.json").write_text(json.dumps(dict(refused=[24] if n else [], missing=[])))
        seam = white.copy()
        seam[n] = 0
        join.pl.cv2.imwrite(str(w / "seam.png"), seam)
        W.append(dict(work=str(w), ticks=30))
    start, work = join.offsets([30, 30]), tmp_path / "work"
    work.mkdir()
    join.work_folder(work, W, start)
    names = sorted(p.name for p in (work / "f4").iterdir())
    assert names == [f"frame_{t:08d}.jpg" for t in (0, 24, start[1], start[1] + 24)]
    assert (work / "f4" / names[3]).read_text() == "photo 1 24" and (work / "masks" / f"{names[3]}.png").exists()
    down = np.load(work / "down.npy")
    assert down[24, 2] == 0 and down[start[1] + 24, 2] == 1
    assert json.loads((work / "refused_masks.json").read_text())["refused"] == [start[1] + 24]
    assert (join.pl.cv2.imread(str(work / "seam.png"), 0)[:3, 0] > 0).tolist() == [False, False, True]


def test_gyro_and_gravity_are_needed(tmp_path, monkeypatch):
    code, _, ran = command_line(tmp_path, monkeypatch, "--set", "gravity=off")
    assert "gravity" in code and not ran
