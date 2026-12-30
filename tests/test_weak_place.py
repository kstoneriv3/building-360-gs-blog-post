"""One weak place that everything else holds is a warning. Whatever speaks for a real break keeps the walk refused."""

import json

import numpy as np

from x5splat.path import score
from x5splat.path.join_check import known_weak
from x5splat.path.score import verdict, weak_but_for_pairs, weak_place


def case(**other):
    sec = np.array([[95, 300], [96, 301], [98, 302], [104, 310], [106, 312], [110, 316], [20, 200]], float)
    seam = dict(from_frame=100 * 24, to_frame=101 * 24, jump_times_usual_step=None, strongest_lost=48)
    a = dict(breaks=[seam], jumps=0, sec=sec, good=np.ones(len(sec), bool), turn=0.4)
    a.update({k: v for k, v in other.items() if k in a})
    a["breaks"] = [{**seam, **other.get("seam", {})}] * other.get("times", 1)
    return weak_place(**a)


def test_one_weak_place_that_all_else_holds():
    assert case() is True


def test_each_sign_of_a_real_break_counts():
    assert not case(times=2)
    assert not case(jumps=1)
    assert not case(seam=dict(jump_times_usual_step=7.1))
    assert not case(seam=dict(strongest_lost=100))
    assert not case(turn=1.2)
    assert not case(turn=None)  # no gyro
    good = np.ones(7, bool)
    good[4] = False  # one of three visits after the place does not fit
    assert not case(good=good)
    assert not case(sec=np.array([[95, 300], [96, 301], [98, 302], [20, 200]], float), good=np.ones(4, bool))  # no visit after it


def test_only_the_number_of_pairs_may_be_missing_for_a_second_solve():
    few = np.array([[95, 300], [104, 310], [106, 312], [110, 316], [20, 200]], float)  # one visit before the place, three after it
    seam = dict(from_frame=100 * 24, to_frame=101 * 24, jump_times_usual_step=None, strongest_lost=38)
    ask = lambda good=(1, 1, 1, 1, 1), turn=0.1, jumps=0, **s: weak_but_for_pairs([{**seam, **s}], jumps, few, np.array(good, bool), turn)
    assert ask() and not weak_place([seam], 0, few, np.ones(5, bool), 0.1)
    assert not ask(good=(0, 1, 1, 1, 1)) and not ask(good=(1, 1, 0, 1, 1))  # a pair there that does not fit speaks for a break
    assert not ask(turn=1.2) and not ask(jumps=1) and not ask(strongest_lost=100) and not ask(jump_times_usual_step=5.0)


def test_the_second_solve_decides_and_gives_a_warning_at_most(tmp_path, monkeypatch):
    (tmp_path / "refused_masks.json").write_text(json.dumps(dict(flag=False)))
    np.savez(tmp_path / "model.npz", placed=np.ones(9, bool))
    q = dict(cannot_pass=None, jumps=0, check="fail", check_problems=["walk: broken at 1 place: 12:40 to 12:41"], reversals=[])
    q |= dict(breaks=[("12:40 to 12:41", None, 144, 16)], weak_place=False, ask_more_pairs=True, held_returns=dict(pairs=1902, good=0.99))
    monkeypatch.setattr(score, "measure", lambda *a: {**q, **verdict(tmp_path, q, 0)})
    for holds, says in ((True, "warning"), (False, "fail")):
        monkeypatch.setattr(score, "second_solve", lambda *a: dict(holds=holds))
        assert score.check(tmp_path, tmp_path)["verdict"] == says == json.loads((tmp_path / "score.json").read_text())["verdict"]
    q["ask_more_pairs"] = False
    monkeypatch.setattr(score, "second_solve", lambda *a: 1 / 0)
    assert score.check(tmp_path, tmp_path)["verdict"] == "fail"


def test_it_needs_nine_of_ten_of_all_pairs(tmp_path):
    (tmp_path / "refused_masks.json").write_text(json.dumps(dict(flag=False)))
    q = dict(
        cannot_pass=None,
        jumps=0,
        check="fail",
        check_problems=["walk: broken at 1 place: 4:47 to 4:48"],
        breaks=[("4:47 to 4:48", None, 198, 26)],
        weak_place=True,
        held_returns=dict(pairs=198, good=0.98),
        reversals=[],
    )
    r = verdict(tmp_path, q, 0)
    assert r["verdict"] == "warning" and "weak place at 4:47" in r["reasons"][0]
    for worse in (
        dict(weak_place=False),
        dict(held_returns=dict(pairs=198, good=0.89)),
        dict(held_returns=dict(pairs=9, good=1.0)),
        dict(cannot_pass="x"),
    ):
        assert verdict(tmp_path, {**q, **worse}, 0)["verdict"] == "fail"


def test_a_join_accepts_only_the_weak_place_it_knows():
    alone = dict(verdict="warning", weak_place=True, breaks=[["4:47 to 4:48", None, 198, 26]])
    seam = dict(time="4:47 to 4:48", jump_times_usual_step=None, strongest_lost=48)
    assert known_weak([seam], alone)
    assert not known_weak([seam], dict(verdict="pass", breaks=[]))
    assert not known_weak([seam], {**alone, "verdict": "fail"})
    assert not known_weak([seam, seam], alone)
    for other in (dict(time="5:10 to 5:11"), dict(jump_times_usual_step=8.0), dict(strongest_lost=400)):
        assert not known_weak([{**seam, **other}], alone)


def test_a_second_solve_reads_its_own_kept_back_pairs(tmp_path):
    for name, pair in (("work", "10-90"), ("place-test", "20-80")):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "held_matches.npz", **{pair: np.full((2, 5, 3), len(name))})
    assert score.held_rays(tmp_path / "work", 10, 90)[0, 0, 0] == 4
    assert score.held_rays(tmp_path / "place-test", 20, 80)[0, 0, 0] == 10
