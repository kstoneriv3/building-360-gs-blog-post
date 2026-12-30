"""The second, more patient solve runs only if it is asked for and only if too many return links go against the first one."""

from types import SimpleNamespace

import numpy as np
import pytest

from x5splat.path import loops, smooth


@pytest.mark.parametrize("percent, against, solves", [(0.0, 9, 1), (10.0, 1, 1), (10.0, 2, 2)])
def test_when_it_runs(monkeypatch, percent, against, solves):
    calls = []
    r = SimpleNamespace(
        s=np.arange(0, 100.0, 1),
        seed=0,
        flag=[],
        on=SimpleNamespace(second_solve_percent=percent, drift_free_start=False),
        log=SimpleNamespace(add=lambda *a, **k: None),
    )

    def solve(r, edges, R, C, stages, rounds):
        calls.append((C.copy(), stages[0][0], rounds))
        r.flag = [0] * (against if len(calls) == 1 else 0)
        return R, C + 1

    monkeypatch.setattr(smooth, "smooth_solve", solve)
    monkeypatch.setattr(loops, "tracks", lambda r, e: (None, 0))
    monkeypatch.setattr(loops, "priors", lambda r, dirs: None)
    monkeypatch.setattr(loops, "rotavg", lambda r, e, p, R: R)
    edges = [(i, i + 1) for i in range(20)] + [(i, i + 60) for i in range(10)]  # ten return links
    loops.solve_path(r, edges, np.zeros(1), np.zeros((3, 3)))
    assert len(calls) == solves
    if solves == 2:
        assert calls[1][1:] == (20.0, 40) and (calls[0][0] == calls[1][0]).all()  # from the same start
    loops.solve_path(r, edges, np.zeros(1), np.zeros((3, 3)))  # later rounds never
    assert len(calls) == solves + 1
