"""Joining walks: the placement of one walk in another, the limits of the check, and what the command refuses."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from x5splat import command
from x5splat.camera import pictures
from x5splat.path import join, join_check
from x5splat.path.geom import expm
from x5splat.path.score import worst_minute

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


def test_the_need_grows_with_the_square_of_the_photos():
    assert 1.85 < join.memory(1133, 3.4e6) < 2.2  # measured: 1.85
    assert 18 < join.memory(6097, 18.291e6) < 22


def three_walks(rows):
    """rows: (walk, walk, how many, error, confirmed)"""
    held = np.array([[a, b, 80, e] for a, b, n, e, _ in rows for _ in range(n)], float)
    agreed = np.array([c for *_, n, _, c in rows for _ in range(n)], bool)
    return join_check.judge(held, np.arange(3), [np.full(9, 0.01)] * 3, {}, (0, 0, 0), (), agreed)


def test_a_wrong_walk_with_few_pairs_does_not_hide_among_others():
    bad, _ = three_walks([(0, 1, 500, 0.1, True), (1, 2, 30, 3.0, True)])
    assert any("walk 3 does not fit" in b for b in bad)


def test_look_alikes_turn_a_refusal_into_a_warning_only_where_every_walk_is_confirmed():
    alike = (0, 1, 80, 3.0, False)
    bad, warn = three_walks([(0, 1, 100, 0.1, True), (1, 2, 20, 0.1, True), alike])
    assert not bad and len(warn) == 1 and "look alike" in warn[0]
    bad, warn = three_walks([(0, 1, 100, 0.1, True), (1, 2, 9, 0.1, True), alike])
    assert len(bad) == 1 and "walk 3 is hardly tested" in warn[0]
    bad, _ = three_walks([(0, 1, 100, 0.1, True), (1, 2, 20, 0.1, True), (0, 1, 80, 3.0, True)])
    assert any("walk 1 does not fit" in b for b in bad) and not any("walk 3" in b for b in bad)


def test_confirmed_asks_the_turns_of_the_pairs_around(tmp_path):
    turned = lambda deg: expm(np.radians([0.0, 0.0, deg]))
    found = [dict(i=i, j=i, R=turned(30.0)) for i in range(5)] + [dict(i=i, j=20 + i, R=turned(40.0 * i)) for i in range(5)]
    (tmp_path / "found").mkdir()
    (tmp_path / "found" / "0-1.pkl").write_bytes(pickle.dumps(found))
    held = np.array([[f["i"], f["j"] + 30, 80, 0.1] for f in (found[0], found[4], found[7])])
    m = dict(walk=np.repeat([0, 1], 30), walk_tick=np.tile(np.arange(30) * 24, 2), R0=np.tile(np.eye(3), (60, 1, 1)), held=held)
    assert join_check.confirmed(tmp_path, m, [(0, 1)]).tolist() == [True, True, False]
    m["R0"][30:] = turned(77.0)  # the second walk placed otherwise: the pairs still agree with each other
    assert join_check.confirmed(tmp_path, m, [(0, 1)]).tolist() == [True, True, False]


def test_too_little_memory_is_said_before_the_solve(tmp_path):
    W = []
    for n in range(2):  # together 2,654 photos: 6.0 GB
        (tmp_path / str(n)).mkdir()
        np.savez(tmp_path / str(n) / "features.npz", off=np.arange(1328) * 3000)
        W.append(dict(work=str(tmp_path / str(n))))
    (tmp_path / "walks.json").write_text(json.dumps(W))
    info = tmp_path / "meminfo"
    info.write_text(f"MemTotal: {32 * 2**20} kB\nMemAvailable: {int(7e9 / 1024)} kB\n")
    join.enough_memory(tmp_path, info)
    info.write_text(f"MemTotal: {32 * 2**20} kB\nMemAvailable: {int(5e9 / 1024)} kB\n")
    with pytest.raises(SystemExit, match="needs about 6 GB of main memory. This computer has 34 GB, of which 5 are free"):
        join.enough_memory(tmp_path, info)


# ---------------------------------------------------------------- the command
def command_line(tmp_path, monkeypatch, *more, refused=(), walk="pass", joined="pass", video=False, same=False, walk_says=None):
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
            more_of = lambda name: (walk_says or {}) if name == "path.score" else {}
            v = walk if name == "path.score" else joined
            (home / "path/score.json").write_text(
                json.dumps(dict(verdict=v, reasons=[] if v == "pass" else [f"{name} says {v}"], **more_of(name)))
            )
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


SHARE = dict(cannot_pass=None, jumps=0, breaks=[], check="warn", held_returns=dict(pairs=776, good=0.62, worst_minute="6:00 to 7:00"))


def test_a_walk_refused_for_its_share_of_pairs_alone_is_joined_and_never_passes(tmp_path, monkeypatch):
    code, r, ran = command_line(tmp_path, monkeypatch, walk="fail", walk_says=SHARE)
    assert code == 0 and r["result"] == "warning" and ran[-1][1] == "splat.export"
    assert any("walk 1 failed its own check" in w and "6:00 to 7:00" in w for w in r["reasons"])


def test_a_refused_join_of_such_a_walk_makes_no_splat(tmp_path, monkeypatch):
    code, r, ran = command_line(tmp_path, monkeypatch, walk="fail", walk_says=SHARE, joined="fail")
    assert code == 1 and r["result"] == "fail" and ran[-1][1] == "path.join_check"


@pytest.mark.parametrize(
    "worse",
    [
        dict(jumps=1),
        dict(breaks=[["6:40", None, 80, 2]]),
        dict(check="fail"),
        dict(cannot_pass="return links contradict the path"),
        dict(held_returns=dict(pairs=776, good=0.95)),
        dict(held_returns=dict(pairs=5, good=0.2)),
    ],
)
def test_any_other_reason_stops_before_the_join(tmp_path, monkeypatch, worse):
    code, r, ran = command_line(tmp_path, monkeypatch, walk="fail", walk_says={**SHARE, **worse})
    assert code == 1 and r["result"] == "fail" and not any(name.startswith("path.join") for _, name, _ in ran)


BREAK = dict(cannot_pass=None, jumps=0, breaks=[["12:40 to 12:41", None, 144, 16]], check="fail", held_returns=dict(pairs=1902, good=0.99))


def test_a_break_stops_the_join_unless_the_user_asks(tmp_path, monkeypatch):
    code, r, ran = command_line(tmp_path, monkeypatch, walk="fail", walk_says=BREAK)
    assert code == 1 and r["result"] == "fail" and not any(name.startswith("path.join") for _, name, _ in ran)


def test_join_doubtful_goes_on_past_a_break_and_never_passes(tmp_path, monkeypatch):
    code, r, ran = command_line(tmp_path, monkeypatch, "--join-doubtful", walk="fail", walk_says=BREAK)
    assert code == 0 and r["result"] == "warning" and any("walk 1 FAILED" in w and "12:40" in w for w in r["reasons"])
    assert all(w["doubtful"] for w in json.loads((tmp_path / "out/work/walks.json").read_text()))


@pytest.mark.parametrize("worse", [dict(jumps=1), dict(cannot_pass="links contradict"), dict(held_returns=dict(pairs=900, good=0.3))])
def test_join_doubtful_does_not_help_a_walk_with_another_fault(tmp_path, monkeypatch, worse):
    code, r, ran = command_line(tmp_path, monkeypatch, "--join-doubtful", walk="fail", walk_says={**BREAK, **worse})
    assert code == 1 and not any(name.startswith("path.join") for _, name, _ in ran)


def test_a_refused_join_with_join_doubtful_makes_no_splat(tmp_path, monkeypatch):
    code, r, ran = command_line(tmp_path, monkeypatch, "--join-doubtful", walk="fail", walk_says=BREAK, joined="fail")
    assert code == 1 and r["result"] == "fail" and ran[-1][1] == "path.join_check"


def test_only_the_breaks_named_before_are_known():
    a, b = dict(time="12:40 to 12:41", jump_times_usual_step=None), dict(time="3:10 to 3:11", jump_times_usual_step=None)
    assert join_check.known_breaks([a], BREAK) and not join_check.known_breaks([a, b], BREAK)
    assert not join_check.known_breaks([{**a, "jump_times_usual_step": 7.0}], BREAK)


def test_the_minute_with_most_misses():
    assert worst_minute([[10, 400], [70, 410], [130, 415], [415, 419]]) == "6:00 to 7:00"
    assert worst_minute([]) is None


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
