"""One weak place that everything else holds is a warning. Whatever speaks for a real break keeps the walk refused."""

import json

import numpy as np

from x5splat.path.join_check import known_weak
from x5splat.path.score import verdict, weak_place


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
