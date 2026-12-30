"""Judge a joined model. Writes score.json with pass, warning or fail. Usage: python -m x5splat.path.join_check WORK OUT

The limits were set before they were used, on joins known to be right and joins made wrong on purpose. They cannot see everything:
between places that look exactly alike, such as two equal bays of a long front, a wrong join can pass."""

import json
import sys
from pathlib import Path

import numpy as np

from . import check_model
from .join import MISS, read, walks
from .score import WEAK
from .stages import moved

SURE, FITS = 60, 0.9  # matches of a held-back place that counts; share of them that must fit
FEW = 10  # with fewer of them the join is hardly tested
BEND, BEND_MOST = 0.3, 1.0  # one-second steps a walk may be bent by the join: median, most
LEAN = 1.0  # degrees between the verticals of two walks


def steps(C, s):
    return np.linalg.norm(np.diff(C, axis=0), axis=1), np.diff(s)


def bend(before, after, s):
    """How far each camera moved within its own walk, in one-second steps: the size and place of the whole walk do not count."""
    d, t = steps(before, s)
    return moved(after, before) * np.median(d) / np.median(d / t)


def judge(held, walk, bends, leans, jumps, left_out=()):
    """Reasons to refuse the join, and warnings. held: rows (camera, camera, matches, error); walk: of each camera; bends: arrays per walk; leans: {(walk, walk): degrees}."""
    bad = [f"walk {n} could not be placed" for n in left_out]
    warn, sure = [], held[held[:, 2] >= SURE]
    share = float((sure[:, 3] < MISS).mean()) if len(sure) else 0.0
    if not len(sure):
        bad.append("no place that two walks share could be kept back to test the join")
    elif share < FITS:
        bad.append(
            f"only {100 * share:.0f}% of {len(sure)} kept-back picture pairs from different walks fit (at least {100 * FITS:.0f}% needed)"
        )
    else:
        ends = walk[sure[:, :2].astype(int)]
        for n in range(len(bends)):  # each walk by itself: in a join of many walks, one that is hardly tested must not hide
            tests = int((ends == n).any(1).sum())
            if tests < FEW:
                warn.append(
                    f"the join of walk {n + 1} is hardly tested: only {tests} kept-back picture pairs tie it to other walks. Look at the splat where they meet before you trust it"
                )
    for n, b in enumerate(bends, 1):
        if not (np.median(b) <= BEND and b.max() <= BEND_MOST):
            bad.append(
                f"the join bends walk {n} by up to {b.max():.2f} steps, median {np.median(b):.2f} (at most {BEND_MOST:g} and {BEND:g})"
            )
    for (a, b), x in leans.items():
        if not x <= LEAN:
            bad.append(f"walks {a} and {b} lean against each other by {x:.1f} degrees (at most {LEAN:g})")
    bad += [f"walk {n} jumps in {j} places in the joined model" for n, j in enumerate(jumps, 1) if j]
    return bad, warn


def run(work, out):
    work, out = Path(work), Path(out)
    W, placed, m = walks(work), read(work / "placed.pkl"), np.load(out / "model.npz")
    w, k, C = m["walk"], m["walk_tick"], m["C"]
    each = [np.flatnonzero(w == n) for n in range(len(W))]
    leans = {(a + 1, b + 1): o["lean"] for (a, b), o in placed["pairs"].items() if o["agree"] >= 5}
    bends = [bend(m["C0"][g], C[g], k[g] / 24) for g in each]
    jumps = [len(check_model.find_jumps(C[g], k[g])[1]) for g in each]
    bad, warn = judge(m["held"], w, bends, leans, jumps, [n + 1 for n in range(len(W)) if n not in placed["T"]])
    report = check_model.check(out, out / "matches.db")
    for name, x in report["walks"].items():  # every walk passed this check alone
        if known_weak(x["breaks"], json.loads((Path(W[int(name[4:]) - 1]["path"]) / "score.json").read_text())):
            warn.append(f"{name}: weak place at {x['breaks'][0]['time']}, known from its own check. Look there in the splat")
        elif x["breaks"]:
            bad.append(f"{name} is broken in the joined model at {', '.join(b['time'] for b in x['breaks'][:12])}")
    broken = {n for n, x in report["walks"].items() if x["breaks"]}
    warn += [p for p in report["problems"] if p.split(":")[0] not in broken]
    lost = int(sum(photos_placed(q) for q in W) - m["placed"].sum())
    if lost > 0:
        warn.append(f"{lost} picture{'s' if lost > 1 else ''} lost their place in the join and stay out of the splat")
    sure = m["held"][m["held"][:, 2] >= SURE]
    pairs = {
        f"{a + 1}-{b + 1}": dict(
            {n: v for n, v in o.items() if n != "T"}, links_used=int(((w[m["links"][:, 0]] == a) & (w[m["links"][:, 1]] == b)).sum())
        )
        for (a, b), o in placed["pairs"].items()
    }
    r = dict(
        verdict="fail" if bad else "warning" if warn else "pass",
        reasons=bad + warn,
        walks=[Path(q["video"]).name for q in W],
        pairs=pairs,
        held_places=dict(pairs=len(sure), good=float((sure[:, 3] < MISS).mean()) if len(sure) else None),
        bend_steps_median_most=[[round(float(np.median(b)), 3), round(float(b.max()), 3)] for b in bends],
        jumps=jumps,
        lens_centres=1,
    )
    (out / "score.json").write_text(json.dumps(r, indent=1))
    return r


def known_weak(breaks, alone):
    """Is the only break of a walk in the joined model the weak place that its own check already found and let pass? alone: score.json of the walk."""
    if len(breaks) != 1 or not alone.get("weak_place") or alone["verdict"] == "fail":
        return False
    b = breaks[0]
    return b["time"] == alone["breaks"][0][0] and b["jump_times_usual_step"] is None and b["strongest_lost"] < WEAK


def photos_placed(q):
    return int(np.load(Path(q["path"]) / "model.npz")["placed"].sum())


if __name__ == "__main__":
    r = run(*sys.argv[1:3])
    print("result:", r["verdict"], "; ".join(r["reasons"]) or "all checks passed", flush=True)
