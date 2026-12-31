"""Estimate the camera poses of one walk. Writes model.npz and sheet.json, the record of every step."""

import json
import resource
import shutil
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from . import checkpoints, extra_points, lenses, metres, solver
from . import pipeline as pl
from .geom import angdeg
from .loops import k_loops, pm
from .pipeline import Run, pmap
from .smooth import smooth_solve
from .solver import residuals
from .stages import apply_lk, calibrate, chain_path, moved, perturb, priors, rotavg
from .turned import turned

SEED = 0


def internal_check(r, R, C, U):
    """From data the solve may use: jumps, reversals against neighbour directions, gyro disagreement, strong links lost, links thrown away."""
    from .check_model import find_jumps

    cnt = np.bincount(U.cam, minlength=r.n)
    pl_ = cnt >= 15
    idx = np.flatnonzero(pl_)
    ratio, jumps, stray = find_jumps(C[idx], r.k[idx])
    near = [(e, d) for e, d in r.E.items() if d and r.s[e[1]] - r.s[e[0]] <= 1.01 and pl_[e[0]] and pl_[e[1]]]
    rev = 0
    gy = []
    lost = []
    fp = np.full(r.off[-1], -1)
    fp[U.feat] = U.pt()
    step = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))
    for (i, j), d in near:
        v = R[i].T @ (C[j] - C[i])
        rev += np.linalg.norm(v) > 0.2 * step and d["sign"] > 0.8 and d["sigt"] < 3 and (v @ d["t"]) < 0
        if r.on.gyro and r.gyro_ok(i, j)[0]:
            gy.append(angdeg(r.I.rel(r.k[i], r.k[j]).T @ R[i].T @ R[j]))
        a, b = fp[r.off[i] + d["m"][:, 0]], fp[r.off[j] + d["m"][:, 1]]
        if d["n"] >= 30 and ((a >= 0) & (a == b)).sum() < 0.05 * d["n"]:
            lost.append((i, j))
    return (
        dict(
            placed=round(float(pl_.mean()), 4),
            jumps=len(jumps),
            reversals=int(rev),
            gyro_p90_deg=round(float(np.percentile(gy, 90)), 3) if gy else None,
            lost_links=len(lost),
        ),
        pl_,
        (jumps or rev > 0 or pl_.mean() < 0.8 or len(lost) > 3 or (gy and np.percentile(gy, 90) > 2)),
    )


def stop_drop(r, acc0, gone, chk):
    """The guard: return links that miss the path may be dropped only if the path is sound and they are few. Otherwise the path may be what is wrong. Returns the reason to drop nothing, or None."""
    if not r.on.link_guard_percent:
        return None
    n = gone + len(r.flag)
    share = 100 * n / max(acc0, 1)
    why = ([f"the path has {chk['jumps']} jumps"] if chk["jumps"] else []) + (
        [f"{n} of {acc0} return links ({share:.1f}%) miss it, more than {r.on.link_guard_percent:g}%"]
        if share > r.on.link_guard_percent
        else []
    )
    return "; ".join(why) or None


def kept_back(r, R):
    """Neighbour photos where the gyro is kept back: their first photo, and how far the path's turn is from the gyro (deg)."""
    a = np.arange(r.n - 1)
    a = a[~r.gyro_ok(a, a + 1) & (np.diff(r.s) <= 1.01)]
    return a, np.atleast_1d(angdeg(np.swapaxes(r.I.rel(r.k[a], r.k[a + 1]), 1, 2) @ np.swapaxes(R[a], 1, 2) @ R[a + 1])) if len(
        a
    ) else np.zeros(0)


def gyro_check(r, R, when, helped):
    """Is a step far off the gyro that was kept back there? Saves the honest numbers: later the gyro is used there too. helped: pairs that the gyro helped to match, left out of the numbers."""
    a, e = kept_back(r, R)
    far = [(round(float(r.s[i]), 2), round(float(x), 1)) for i, x in zip(a, e) if x > r.on.gyro_far_deg]
    free = e[[(i, i + 1) not in helped for i in a.tolist()]] if len(a) else e
    r.log.d["kept_back_gyro"] = dict(
        when=when,
        steps=len(free),
        left_out=len(e) - len(free),
        deg_p50_p90_max=np.percentile(free, [50, 90, 100]).round(3).tolist() if len(free) else None,
        over_limit=far,
    )
    r.log.add(
        "   kept-back gyro check, " + when, "TOO FAR OFF: again with the gyro everywhere" if far else "done", **r.log.d["kept_back_gyro"]
    )
    return bool(far)


def two_lenses(r, edges, R, C, U, X, chk, pl_, bad):
    """The last step: the two lenses at their own places. Same links, tight limits only, length held in metres. Returns the better path; keeps the one before in one_centre.npz."""
    say = lambda why, status="NOT USED", **k: r.log.add("12 two lens centres", status, **(dict(reason=why) if why else {}), **k)
    old = R, C, U, X, chk, pl_, bad
    if chk.get("cannot_pass") or chk["jumps"]:
        say("the path is not sound without them")
        return old
    m = metres.per_unit(r, R, C, U)
    if not m["units_per_metre"]:
        say("the accelerometer gives no reliable size on this walk", **m)
        print(
            "NOTE: the distance between the two lenses was left out, because the accelerometer gives no reliable size on this walk",
            flush=True,
        )
        return old
    both = pl_[1:] & pl_[:-1]
    steps = lambda C: np.linalg.norm(np.diff(C, axis=0), axis=1) * both
    length = float(steps(C).sum())
    M = length / m["units_per_metre"]
    flags = len(r.flag)
    solver.LENS, solver.HOLD = lenses.offsets(r.clip, r.on.lens_distance_mm / 1000), steps(C) * M / length
    placed = pl_
    R, C1, U, X, log = smooth_solve(r, edges, R, C * M / length, ((0.6, 0), (0.3, 0)), 40)
    chk, pl_, bad = internal_check(r, R, C1, U)
    size = 100 * (float(np.median(steps(C1)[both] / np.maximum(steps(C)[both], 1e-12))) * length / M - 1)
    worse = [
        w
        for w, x in (
            ("jumps", chk["jumps"] > old[4]["jumps"]),
            ("reversals", chk["reversals"] > old[4]["reversals"]),
            ("internal checks", bool(bad) and not old[6]),
            ("photos not placed", pl_.sum() < old[5].sum()),
            ("return links against the path", len(r.flag) > flags),
            ("size", abs(size) > 2),
        )
        if x
    ]
    say(
        "worse than one centre: " + ", ".join(worse) if worse else None,
        "TAKEN BACK" if worse else "done",
        metres=round(M, 1),
        iterations=[l["iterations"] for l in log],
        links_against_before_after=[flags, len(r.flag)],
        moved_steps_p50_max=pm(moved(C1[placed], C[placed])),
        size_change_percent=round(size, 2),
        **m,
        **chk,
    )
    if worse:
        solver.LENS, solver.HOLD = None, None
        print("NOTE: the distance between the two lenses was taken back, because it made this path worse: " + ", ".join(worse), flush=True)
        return old
    np.savez_compressed(r.out / "one_centre.npz", k=r.k, R=old[0], C=old[1], placed=old[5])
    return R, C1, U, X, chk, pl_, bad


def solve(clip, out, seed=SEED, again=None):
    out = Path(out)
    t0 = again[0] if again else time.time()
    np.random.seed(seed)
    r = Run(clip, seed, out)
    r.log.d["switches"] = vars(r.on)
    pl.RUN = r
    saved = out / "ckpt" if again else checkpoints.use(out)
    if again:
        r.heldblock[:] = False
        r.log.d.update(first_try=again[1], kept_back_gyro=dict(again[2], first_try=True))
        r.log.add("0 started again from the matching, with the gyro everywhere", lost_seconds=round(time.time() - t0, 1))
    r.log.add("1 inputs read", frames=r.n, extra_frames=int((r.k % 24 > 0).sum()), features=int(r.off[-1]))
    q_ = json.loads((Path(clip) / "refused_masks.json").read_text())
    tm = lambda v: [f"{x // 1440}:{x // 24 % 60:02d}" for x in v]
    r.log.add(
        "1 mask check",
        refused=tm(q_["refused"]),
        missing=tm(q_["missing"]),
        cannot_fill=tm(q_["unfilled"]),
        usual_share_kept=round(q_["usual"], 3),
        FLAG=bool(q_["flag"]),
    )
    j_ = r.sky[np.isin(np.repeat(np.arange(r.n), np.diff(r.off)), r.base)]
    r.log.add(
        "1 sky left out of the return-link search",
        share_of_features=round(float((j_ == 1).mean()), 4),
        whole_seconds_not_judged=int(sum((r.sky[r.F(i)] < 0).any() for i in r.base)),
    )
    if r.on.gyro and not r.sync():
        raise SystemExit(
            "The gyro does not fit the pictures in time. This video cannot be solved. Either the file was changed, or the pictures show too little to tell how the camera turned: too dark, or most of the view very near"
        )
    edges = r.neighbour_pairs()
    z_ = pmap(pl._pair, edges)
    r.E = {e: d for e, d in z_ if d and "m" in d}
    hit = [(e, "m" in d) for e, d in z_ if d and d.get("gyrocheck")]
    n1 = np.array([r.E[a, a + 1]["n"] if (a, a + 1) in r.E else 0 for a in range(r.n - 1)])
    r.log.add(
        "4 neighbour matching",
        pairs=len(edges),
        verified=len(r.E),
        chain_matches_p5_p50=np.percentile(n1, [5, 50]),
        chain_links_missing=int((n1 == 0).sum()),
        guided=int(sum(d["guided"] for d in r.E.values())),
    )
    r.log.add(
        "4 gyro check in kept-back blocks",
        pairs=[(int(r.k[a]), int(r.k[b])) for (a, b), _ in hit],
        matched_again=sum(x for _, x in hit),
        left_out=sum(not x for _, x in hit),
    )
    if r.I.from_pictures and (odd := r.odd_turns()):
        z_ = pmap(pl._odd, list(odd.items()))
        hit = {e: d for e, d in z_ if d and angdeg(odd[e].T @ d["R"]) < 15}
        r.log.add("4 turns unlike their neighbours", pairs=[(int(r.k[a]), int(r.k[b])) for a, b in odd], matched_again=len(hit))
        [r.E.pop(e) for e in odd]
        r.E.update(hit)
    if r.on.gyro:
        calibrate(r)
    watch = r.on.gyro and r.on.gyro_everywhere and not again
    helped = {e for e, _ in hit}
    restart = lambda: solve(clip, out, seed, (t0, r.log.d["steps"], r.log.d["kept_back_gyro"]))
    if r.on.fine_correction:
        L2 = dict(pmap(pl._lk, [(e, d) for e, d in r.E.items()]))
        r.E = L2
        ep = np.array([d["epi"] for d in L2.values()])
        m, sh = apply_lk(r, list(L2))
        r.log.add(
            "4 Lucas-Kanade refinement",
            matches=int(m),
            accepted=round(float(np.mean(np.concatenate([d["lkok"] for d in L2.values()]))), 3),
            median_shift_deg=sh.round(4),
            pair_error_before_after_deg=np.median(ep, 0).round(4),
        )
    near = sorted(r.E)
    R, C, T = chain_path(r, near)
    r.share = 1.0
    acc = set()
    if watch and gyro_check(r, R, "after the chain", helped):
        return restart()
    if r.on.return_links:
        acc, R, C, T, _ = k_loops(r, near, R, C, T)
    if watch:
        if gyro_check(r, R, "after the return links", helped):
            return restart()
        r.heldblock[:] = False  # from here on the gyro is used everywhere. No solve is added: these are the usual last ones

    def final(edges, R, C):
        return smooth_solve(r, edges, rotavg(r, edges, priors(r), R), perturb(r, C, seed, 0.1))

    R, C, U, X, log = final(near + sorted(acc), R, C)
    chk, pl_, bad = internal_check(r, R, C, U)
    r.log.add(
        "9 global solve",
        points=U.n,
        observations=len(U.cam),
        error_deg=np.median(np.degrees(residuals(U, R, C, X))).round(4),
        iterations=[l["iterations"] for l in log],
    )
    r.log.add("10 internal checks", **chk, verdict="fail" if bad else "pass")
    acc0, gone, first = len(acc), 0, None
    for q in range(3):  # return links that end up against the path are taken out and the path is solved again
        if not r.flag:
            break
        stop = stop_drop(r, acc0, gone, chk)
        if stop:
            if first:
                acc, R, C, U, X, log, chk, pl_, bad = first  # an earlier round had dropped some: back to the path before any was dropped
            bad = True
            chk = dict(chk, cannot_pass="return links contradict the path, none dropped: " + stop)
            r.log.add(
                "9 guard on dropping return links",
                "WARNING: NOTHING DROPPED, THIS RUN CANNOT PASS",
                reason=stop,
                contradicted=len(r.flag),
                dropped_before_and_put_back=gone,
            )
            break
        first = first or (set(acc), R, C, U, X, log, chk, pl_, bad)
        gone += len(r.flag)
        acc = acc - set(r.flag)
        r.log.add(
            "9 return links taken out",
            links=[(round(float(r.s[a]), 1), round(float(r.s[b]), 1)) for a, b in r.flag[:40]],
            count=len(r.flag),
        )
        R, C, U, X, log = final(near + sorted(acc), R, C)
        chk, pl_, bad = internal_check(r, R, C, U)
        r.log.add("10 internal checks", **chk, verdict="fail" if bad else "pass")
    no = turned(r.I, r.k, R, pl_) if r.on.turned_check else None
    r.log.add(
        "11 path turned over?",
        "WARNING: THIS RUN CANNOT PASS" if no else "no" if r.on.turned_check else "SWITCHED OFF",
        **(dict(reason=no) if no else {}),
    )
    if no:
        chk = dict(chk, cannot_pass="; ".join(x for x in (chk.get("cannot_pass"), no) if x))
    if r.on.lens_distance_mm:
        R, C, U, X, chk, pl_, bad = two_lenses(r, near + sorted(acc), R, C, U, X, chk, pl_, bad)
    export(r, out, R, C, U, X, pl_, near + sorted(acc))
    r.log.d.update(
        total_seconds=round(time.time() - t0, 1),
        minutes_of_video=r.s[-1] / 60,
        loops=len(acc),
        result=chk,
        peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
    )
    r.log.add("saved")
    extra_points.build(clip, out)
    shutil.rmtree(saved, ignore_errors=True)


def export(r, out, R, C, U, X, placed, edges):
    """model.npz, plus images.bin and a small matches database for check_model.py."""
    np.savez_compressed(
        out / "model.npz",
        k=r.k,
        R=R,
        C=C,
        placed=placed,
        X=X,
        off=U.off,
        cam=U.cam,
        feat=U.feat,
        b=U.b.astype(np.float32),
        acc=np.array(edges),
        **({} if solver.LENS is None else dict(lens_m=r.on.lens_distance_mm / 1000, lens_axis=lenses.axis(r.clip))),
    )
    write_model(r, out, R, C, U, placed, edges, [f"frame_{k:08d}.jpg" for k in r.k.tolist()])


def write_model(r, out, R, C, U, placed, edges, names):
    """images.bin and matches.db. names: of every camera."""
    fp = np.full(r.off[-1], -1, np.int64)
    fp[U.feat] = U.pt()
    with open(out / "images.bin", "wb") as f:
        ids = np.flatnonzero(placed)
        f.write(struct.pack("<Q", len(ids)))
        for i in ids:
            q = Rot.from_matrix(R[i].T).as_quat()[[3, 0, 1, 2]]
            f.write(struct.pack("<I7dI", i + 1, *q, *(-R[i].T @ C[i]), 1))
            f.write(names[i].encode() + b"\0")
            v = r.ray[r.F(i)]
            a = np.zeros(len(v), [("xy", "<f8", 2), ("p", "<i8")])
            a["xy"] = np.stack(
                [(np.arctan2(v[:, 0], v[:, 2]) / (2 * np.pi) + 0.5) * 1600, (np.arcsin(np.clip(v[:, 1], -1, 1)) / np.pi + 0.5) * 800], 1
            )
            a["p"] = fp[r.F(i)]
            f.write(struct.pack("<Q", len(v)))
            f.write(a.tobytes())
    (out / "matches.db").unlink(missing_ok=True)
    c = sqlite3.connect(out / "matches.db")
    c.execute("create table images(image_id integer, name text)")
    c.execute("create table two_view_geometries(pair_id integer, rows integer, data blob)")
    c.executemany("insert into images values(?,?)", [(i + 1, n) for i, n in enumerate(names)])
    c.executemany(
        "insert into two_view_geometries values(?,?,?)",
        [((i + 1) * 2147483647 + j + 1, len(r.E[i, j]["m"]), r.E[i, j]["m"].astype(np.uint32).tobytes()) for i, j in edges],
    )
    c.commit()
    c.close()


if __name__ == "__main__":
    solve(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else SEED)
