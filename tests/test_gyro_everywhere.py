"""The kept-back gyro is compared first, the number is saved, and a step far off starts the solve again."""

from types import SimpleNamespace

import numpy as np
import pytest

from x5splat.path import run
from x5splat.path.geom import expm


def fake(turn_deg, at=3, kept=(3, 6)):
    n, said = 10, []
    R = np.repeat(np.eye(3)[None], n, 0)
    R[at + 1 :] = expm(np.array([[0, np.radians(turn_deg), 0]]))[0]
    I = SimpleNamespace(rel=lambda a, b: np.repeat(np.eye(3)[None], len(a), 0))
    log = SimpleNamespace(d={}, add=lambda *a, **k: said.append(a[1]))
    r = SimpleNamespace(
        n=n,
        s=np.arange(n) * 1.0,
        k=np.arange(n) * 24,
        I=I,
        log=log,
        on=SimpleNamespace(gyro_far_deg=3.0),
        gyro_ok=lambda a, b: ~np.isin(a, kept),
    )
    return r, R, said


@pytest.mark.parametrize("turn, far", [(2.9, False), (3.1, True)])
def test_limit(turn, far):
    r, R, said = fake(turn)
    assert run.gyro_check(r, R, "here", set()) == far
    q = r.log.d["kept_back_gyro"]
    assert q["steps"] == 2 and q["deg_p50_p90_max"][2] == pytest.approx(turn, abs=0.01) and len(q["over_limit"]) == far


def test_a_step_where_the_gyro_is_used_does_not_count():
    r, R, _ = fake(9.0, at=4)
    assert not run.gyro_check(r, R, "here", set())


def test_a_pair_the_gyro_helped_is_checked_but_not_quoted():
    r, R, _ = fake(9.0)
    assert run.gyro_check(r, R, "here", {(3, 4)}) and r.log.d["kept_back_gyro"]["steps"] == 1 and r.log.d["kept_back_gyro"]["left_out"] == 1
