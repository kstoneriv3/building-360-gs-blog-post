"""Judge a finished path with data that the solve never used: kept-back return pairs, gyro blocks and accelerometer samples. Writes score.json with pass, warning or fail."""

import json
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..camera.spheretrack import Faces, rotation, track
from . import audit, check_model, lenses, no_sensors
from .data import grey
from .geom import angdeg, epifit, epipolar, expm, rays, unit, vecdeg
from .gyrocal import calibrated
from .matchlib import best, verify
from .turned import turned

GOOD_SHARE, FEW_PAIRS = 0.9, 10
LEFT_OUT = 0.2  # at most this share of the kept-back pairs may be left out of the judgement
WEAK, BESIDE, EACH_SIDE, ACROSS = (
    100,
    10,
    3,
    1.0,
)  # matches, seconds, pairs, degrees: when a broken place is only a weak one, see weak_place()


def load_model(p):
    """k, R, C, X, obs (camera index, point index, ray)."""
    z = np.load(Path(p) / "model.npz")
    g = z["placed"]
    idx = np.cumsum(g) - 1
    pt = np.repeat(np.arange(len(z["off"]) - 1), np.diff(z["off"]))
    o = g[z["cam"]]
    return z["k"][g], z["R"][g], z["C"][g], z["X"], idx[z["cam"][o]], pt[o], z["b"][o].astype(float)


def beside(h, sec, rows, tick, I, reach):
    """How far the turn of pair h is from what each pair within `reach` seconds at both ends says, carried over with the gyro (degrees)."""
    n = np.flatnonzero((abs(sec - sec[h]) <= reach).all(1))
    n = [m for m in n if m != h and all(not I.from_pictures or I.sure(*sorted((tick[h, e], tick[m, e]))) for e in (0, 1))]
    if not n:
        return np.zeros(0)
    say = np.array([I.rel(tick[h, 0], tick[m, 0]) @ expm(rows[m, 4:7]) @ I.rel(tick[m, 1], tick[h, 1]) for m in n])
    return np.atleast_1d(angdeg(expm(rows[h, 4:7]).T @ say))


def turned_alone(sec, rows, I, reach=6, limit=3.0, few=3):
    """Which pairs of places seen twice say something else than the pairs around them. Along a row of equal windows the matches of one pair can slip to
    the next window, and matches in one small patch do not fix a turn. Then its turn is off by several degrees from what the pairs within
    `reach` seconds at both ends say, carried over with the gyro. The path is not asked: where the path is wrong, the pairs still agree.
    A pair with fewer than `few` such neighbours is not judged. sec: the two seconds of each pair, rows: what audit.py found, I: the gyro."""
    tick = np.round(sec * 24).astype(int)
    alone = np.zeros(len(sec), bool)
    for h in range(len(sec)):
        off = beside(h, sec, rows, tick, I, reach)
        alone[h] = len(off) >= few and np.median(off) > limit
    return alone


def confirmed(sec, rows, held, I, reach=6, near=1.0, few=3):
    """Which of the kept-back pairs are confirmed by the pairs around them: at least `few` of those within `reach` seconds at both ends, and at
    least half of them, agree with its turn to `near` degrees. Photos of two different spots that look alike rarely agree so well. The path is not asked."""
    tick, sure = np.round(sec * 24).astype(int), []
    for h in np.flatnonzero(held):
        off = beside(h, sec, rows, tick, I, reach)
        sure.append((off < near).sum() >= few and (off < near).mean() >= 0.5)
    return np.array(sure, bool)


def unseen(s, end, least=30, few=3):
    """The longest stretches of a walk, up to `few` of more than `least` seconds, in which no confirmed pair starts or ends. If a part of the path
    in there is off, the second look cannot see it. s: the two seconds of each confirmed pair, end: the last second of the walk."""
    t = np.unique(np.concatenate([[0.0], s.ravel(), [end]]))
    gaps = sorted(((b - a, a, b) for a, b in zip(t, t[1:]) if b - a > least), reverse=True)[:few]
    return sorted((float(a), float(b)) for _, a, b in gaps)


def second_look(s, sure, good):
    """Do the confirmed pairs fit? Asked only where too few of all pairs do. s: the two seconds of each kept-back pair. Nine of ten must fit, over
    the whole walk and also among those that span any one moment: a path that is wrong from some moment on is seen by the pairs across it."""
    s = np.sort(s, 1)
    across = [m for t in np.unique(s) + 0.5 if (m := sure & (s[:, 0] < t) & (s[:, 1] >= t)).sum() >= 5]
    worst = min((float(good[m].mean()) for m in across), default=None)
    share = float(good[sure].mean()) if sure.any() else None
    return dict(
        pairs=int(sure.sum()),
        good=share,
        worst_moment=worst,
        fits=bool(sure.sum() >= FEW_PAIRS and share >= GOOD_SHARE and worst is not None and worst >= GOOD_SHARE),
    )


def left_out(sec, rows, held, I):
    """Which of the kept-back pairs are not judged, and how many are out of line. If those are more than a fifth, all pairs are judged:
    so many cannot all be look-alikes, and the test must not become empty."""
    alone = turned_alone(sec, rows, I)[held]
    n = int(alone.sum())
    return (alone if n <= LEFT_OUT * len(alone) else np.zeros(len(alone), bool)), n


def weak_place(breaks, jumps, sec, good, turn):
    """Is the only broken place of a walk one where the pictures say little, and does everything else hold it? Then it is a warning.
    A break in a well seen place kills strong pairs of neighbours, and the visits before or after it no longer fit. All must hold:
    the walk has one break and no jump; no pair that died there had WEAK matches; within BESIDE seconds before and after it at least
    EACH_SIDE kept-back pairs start or end, and GOOD_SHARE of each side fit; the turn across it is the one of the gyro, to ACROSS degrees.
    breaks: what check_model.py found. sec: the two seconds of each kept-back pair, good: does it fit. turn: degrees off the gyro, None without a gyro."""
    return weak_but_for_pairs(breaks, jumps, sec, good, turn) and beside_place(breaks[0], sec, good)[1]


def beside_place(b, sec, good):
    """Fitting and all kept-back pairs that start or end shortly before a place, and shortly after it; and are there enough on both sides?"""
    side = [[int(good[m].sum()), int(m.sum())] for m in audit.near_place(sec, b["from_frame"] / 24, b["to_frame"] / 24, BESIDE)]
    return side, all(n >= EACH_SIDE for _, n in side)


def weak_but_for_pairs(breaks, jumps, sec, good, turn):
    """All that weak_place() asks, but the number of kept-back pairs around the place. Then second_solve() can ask more of them."""
    if len(breaks) != 1 or jumps or breaks[0]["jump_times_usual_step"] is not None:
        return False
    fits = all(f >= GOOD_SHARE * n for f, n in beside_place(breaks[0], sec, good)[0])
    return bool(breaks[0]["strongest_lost"] < WEAK and fits and turn is not None and turn < ACROSS)


def second_solve(clip, folder):
    """Few of the kept-back pairs may lie around a weak place by chance. Then the walk is solved again with ALL pairs around the place kept back, and
    those are asked. Returns the fitting and all pairs before and after the place, and whether the place holds. The first path stays the result."""
    seconds = [t / 24 for t in json.loads((Path(folder) / "score.json").read_text())["break_ticks"][0]]
    home = Path(folder).parent / "place-test"
    work, out = home / "work", home / "path"
    work.mkdir(parents=True, exist_ok=True)
    for p in Path(clip).iterdir():
        if p.name not in ("held_matches.npz", "lk_dirs.npz", "weak_place.json") and not (work / p.name).exists():
            (work / p.name).symlink_to(p.resolve())
    (work / "weak_place.json").write_text(json.dumps(dict(seconds=seconds)))
    print(f"  the walk is solved again to test the place at {seconds[0]:.0f} s", flush=True)
    threads = {k: "4" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    with open(home / "log.txt", "w") as log:
        line = [sys.executable, "-m", "x5splat.path.run", str(work), str(out)]
        done = subprocess.run(line, env={**os.environ, **threads}, stdout=log, stderr=log).returncode == 0
    if not done:  # the folder stays, its log says why
        return dict(before=None, after=None, turn_deg=None, holds=False)
    q = measure(work, out)
    shutil.rmtree(home)
    return dict(q["place_test"], holds=q["place_test"]["holds"] and q["verdict"] != "fail")


def shares(v, at, digits=3):
    """Percentiles of v, or None if there is nothing to measure: a recording of a few seconds may have no calm moment."""
    return np.percentile(v, at).round(digits).tolist() if len(v) else None


def measure(clip, folder):
    I = calibrated(clip)
    k, Rm, C, X, oc, op, ob = load_model(folder)
    s = k / 24
    pos = {int(q): i for i, q in enumerate(k)}
    out = {}
    sh_ = Path(folder) / "sheet.json"
    out["cannot_pass"] = json.loads(sh_.read_text()).get("result", {}).get("cannot_pass") if sh_.exists() else None
    step = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)[np.diff(k) == 24])
    base = np.arange(0, (I.n - 1) // 24 * 24 + 1, 24)
    out["placed_1hz"] = float(np.mean([q in pos for q in base]))
    rep = check_model.check(folder, Path(folder) / "matches.db")
    out["check"] = rep["status"]
    w = next(iter(rep["walks"].values()))
    out["breaks"] = [(b["time"], b["jump_times_usual_step"], b["matches_across"], b["matches_that_survived"]) for b in w["breaks"]]
    out["break_ticks"] = [(b["from_frame"], b["to_frame"]) for b in w["breaks"]]
    out["stray"] = len(w["stray_cameras"])
    out["check_warnings"] = rep["warnings"]
    out["check_problems"] = rep["problems"]
    _, jumps, _ = check_model.find_jumps(C, k)
    out["jumps"] = len(jumps)
    # 2 reversals: LK direction measured inside each second, on the middle 0.25 s pair, image rotation only
    L = lk_dirs(clip)
    rev = []
    ang = []
    for a, t, sg in L:
        i, j = pos.get(a), pos.get(a + 24)
        if i is None or j is None or (I.from_pictures and not I.sure(a, a + 6)):
            continue
        v = Rm[i].T @ (C[j] - C[i])
        if np.linalg.norm(v) < 0.3 * step:
            continue
        e = float(vecdeg(I.rel(a, a + 6) @ t, v))
        ang.append(e)
        if e > 90:
            rev.append(a / 24)
    out["reversals"] = rev
    out["direction_deg_p50_p90"] = shares(ang, [50, 90], 2)
    # 3 held returns
    lens = lenses.of_model(clip, folder)
    out["lens_centres"] = 2 if lens else 1
    sec, rows, held, epi = audit.held(clip)
    alone, out_of_line = left_out(sec, rows, held, I)
    er, rr, lost = [], [], []
    for (a, b), r_ in zip(sec[held], rows[held]):
        i, j = pos.get(round(a * 24)), pos.get(round(b * 24))
        lost.append(i is None or j is None)
        if lost[-1]:
            er.append(180.0)
            rr.append(180.0)
            continue
        p, q = held_rays(clip, int(r_[0]), int(r_[1]))
        er.append(float(np.degrees(np.median(epipolar(p, q, Rm[i], Rm[j], C[i], C[j], lens)))))
        rr.append(float(angdeg(expm(r_[4:7]).T @ Rm[i].T @ Rm[j])))
    er, rr = np.array(er), np.array(rr)
    every = (er < 0.5) & (rr < 5)
    er, g, miss, eid = er[~alone], every[~alone], int(sum(x for x, y in zip(lost, alone) if not y)), epi[held][~alone]
    out["held_returns"] = dict(
        pairs=len(er),
        missing=miss,
        out_of_line=out_of_line,
        left_out=[(int(x), int(y)) for x, y in sec[held][alone]],
        good=float(g.mean()) if len(g) else None,
        episodes=len(set(eid)),
        episodes_good=float(np.mean([g[eid == e].mean() > 0.5 for e in set(eid)])) if len(g) else None,
        median_error_deg=float(np.median(er)) if len(g) else None,
        worst_minute=worst_minute(sec[held][~alone][~g]),
        bad_pairs=[(float(x), float(y)) for (x, y), z in zip(sec[held][~alone], g) if not z][:400],
    )
    if len(g) >= FEW_PAIRS and g.mean() < GOOD_SHARE:
        sure = confirmed(sec, rows, held, I)
        out["second_look"] = dict(second_look(sec[held], sure, every), unseen=unseen(sec[held][sure], s[-1]))
    if out["breaks"]:
        i, j = (pos.get(t) for t in out["break_ticks"][0])
        off = None if I.from_pictures or i is None or j is None else float(angdeg(I.rel(k[i], k[j]).T @ Rm[i].T @ Rm[j]))
        alone = len(rep["problems"]) == 1
        out["weak_place"] = alone and weak_place(w["breaks"], out["jumps"], sec[held], every, off)
        out["ask_more_pairs"] = alone and not out["weak_place"] and weak_but_for_pairs(w["breaks"], out["jumps"], sec[held], every, off)
    asked = Path(clip) / "weak_place.json"
    if asked.exists():
        a, b = (round(t * 24) for t in json.loads(asked.read_text())["seconds"])
        side, enough = beside_place(dict(from_frame=a, to_frame=b), sec[held], every)
        turn = float(angdeg(I.rel(a, b).T @ Rm[pos[a]].T @ Rm[pos[b]])) if a in pos and b in pos else None
        fits = enough and all(f >= GOOD_SHARE * n for f, n in side)
        out["place_test"] = dict(before=side[0], after=side[1], turn_deg=turn, holds=bool(fits and turn is not None and turn < ACROSS))
    # 4 tilt on accelerometer samples not used
    u, nrm, sd = I.up(k)
    lim = 0.15 if ((abs((g_ := I.up(base))[1] - 1) < 0.05) & (g_[2] < 0.15)).sum() >= 100 else np.median(g_[2])
    calm = (abs(nrm - 1) < 0.05) & (sd < lim)
    W = np.einsum("nij,nj->ni", Rm, u)
    up = unit(np.median(W[calm], 0))
    up = unit(np.median(W[calm & (vecdeg(W, up) < 15)], 0))
    hs = np.load(Path(clip) / "features.npz")["k"][2::5]
    hh = np.isin(k, hs) & (k % 24 == 0)
    out["tilt_deg_p50_p90"] = shares(vecdeg(W[calm & hh], up), [50, 90])
    out["tilt_all_frames_p50"] = (shares(vecdeg(W[calm & np.isin(k, hs)], up), [50]) or [None])[0]
    q = [vecdeg(unit(W[m].mean(0)), up) for a in np.arange(0, s[-1], 20) if (m := (s >= a) & (s < a + 20) & calm).sum() > 6]
    out["tilt_20s_means_p50_max"] = shares(q, [50, 100])
    no = turned(I, k, Rm)
    out["turned"] = no
    if no and not (out["cannot_pass"] or "").count("path turned over"):
        out["cannot_pass"] = "; ".join(x for x in (out["cannot_pass"], no) if x)
    touched = [
        p
        for q in (json.loads(sh_.read_text())["steps"] if sh_.exists() else [])
        if q["step"] == "4 gyro check in kept-back blocks"
        for p in q["pairs"]
    ]
    skip = lambda a: any(x < a + 24 and y > a for x, y in touched)
    left = 0  # the gyro helped there: no longer independent of it
    # 5 gyro samples not used (bias from the clip's own 80 image rotations, not from any arm)
    hb = np.random.default_rng(777).random(int((s_last(clip) + 1) // 5) + 1) < 0.1
    e = []
    for a in base[:-1] if not I.from_pictures else ():
        if a in pos and a + 24 in pos and hb[int(a / 24 // 5)] and hb[int((a / 24 + 1) // 5)]:
            if skip(a):
                left += 1
                continue
            i, j = pos[a], pos[a + 24]
            e.append(float(angdeg(I.rel(a, a + 24).T @ Rm[i].T @ Rm[j])))
    out["held_gyro_deg_p50_p90"] = shares(e, [50, 90])
    out["held_gyro_n"] = len(e)
    out["held_gyro_left_out"] = left
    saved = json.loads(sh_.read_text()).get("kept_back_gyro") if sh_.exists() else None
    if saved:
        out["held_gyro_deg_p50_p90"], out["held_gyro_n"], out["held_gyro_left_out"], out["kept_back_gyro"] = (
            saved["deg_p50_p90_max"] and saved["deg_p50_p90_max"][:2],
            saved["steps"],
            saved["left_out"],
            saved,
        )  # measured before the gyro was used there: only that number is independent
    if I.from_pictures:
        for q in ("tilt_deg_p50_p90", "tilt_all_frames_p50", "tilt_20s_means_p50_max"):
            out[q] = None  # there is no accelerometer
        up, out["not_checked"] = no_sensors.report(I, k, Rm, C)
        at = (
            np.abs(np.arange(I.n)[:, None] - k[None]).argmin(1)
            if I.n * len(k) < 1e7
            else np.clip(np.searchsorted(k, np.arange(I.n)), 0, len(k) - 1)
        )
        np.save(Path(folder) / "down.npy", -(Rm.transpose(0, 2, 1) @ up)[at])
    out.update(verdict(clip, out, int(len(np.load(Path(folder) / "model.npz")["k"]) - len(k))))
    write(out, folder)
    return out


def where(look):
    """The part of the warning that says where in the walk to look first."""
    m = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
    at = [f"{m(a)} to {m(b)}" for a, b in look.get("unseen", [])]
    return f", first at {', '.join(at)} of the walk: there no confirmed pair starts or ends, so an error could stay unseen" if at else ""


def verdict(clip, q, unplaced):
    """fail, warning or pass, and why, in plain words."""
    bad, warn = [], []
    h = q["held_returns"]
    if q["cannot_pass"]:
        bad.append(q["cannot_pass"])
    if q["jumps"]:
        bad.append(f"the path jumps in {q['jumps']} places")
    enough = h["pairs"] >= FEW_PAIRS and h["good"] >= GOOD_SHARE
    if q["check"] == "fail" and q.get("weak_place") and enough:
        warn.append(f"weak place at {q['breaks'][0][0]}: the pictures there hold the path together only loosely. Look there in the splat")
    elif q["check"] == "fail":
        bad += q["check_problems"]
    look = q.get("second_look")
    if look and look["fits"] and not bad and not q.get("breaks"):  # never where a jump, a break or anything else speaks against the path
        warn.append(
            f"only {100 * h['good']:.0f}% of {h['pairs']} kept-back picture pairs fit the path. But of the {look['pairs']} that other pairs around them confirm, {100 * look['good']:.0f}% fit. "
            "Probably photos of different spots that look alike were mixed up. Look for doubled walls before you trust the path"
            + where(look)
        )
    elif h["pairs"] >= FEW_PAIRS and h["good"] < GOOD_SHARE:
        bad.append(
            f"only {100 * h['good']:.0f}% of {h['pairs']} kept-back picture pairs from different visits fit the path (at least {100 * GOOD_SHARE:.0f}% needed)"
        )
    if h["pairs"] < FEW_PAIRS:
        warn.append(
            f"the walk hardly returns to places seen before ({h['pairs']} kept-back pairs), so drift over the walk could not be checked"
        )
    if q["check"] == "warn":
        warn += q["check_warnings"]
    if len(q["reversals"]) > 3:
        warn.append(f"the walking direction disagrees with the pictures at {len(q['reversals'])} moments")
    if unplaced:
        warn.append(
            f"{unplaced} picture{'s' if unplaced > 1 else ''} could not be placed and stay{'' if unplaced > 1 else 's'} out of the splat"
        )
    if json.loads((Path(clip) / "refused_masks.json").read_text())["flag"]:
        warn.append("several people masks failed the mask check; look at the masks")
    return dict(verdict="fail" if bad else "warning" if warn else "pass", reasons=bad + warn)


def only_pairs(q):
    """Was this walk refused for the share of its kept-back pairs alone? Then a join may still try it: look-alike spots make right paths fail so, and
    the join has tests of its own. Any other reason, a jump or a break stops. q: score.json of the walk."""
    h = q.get("held_returns") or {}
    other = q.get("cannot_pass") or q.get("jumps") or q.get("breaks") or q.get("check", "fail") == "fail"
    return q["verdict"] == "fail" and not other and h.get("pairs", 0) >= FEW_PAIRS and h["good"] < GOOD_SHARE


def only_breaks(q):
    """Was this walk refused for breaks alone, with no jump, no links against the path, and its kept-back pairs in order? With --join-doubtful a join
    may still try it: where the pictures say little for a second, a right path can look broken. q: score.json of the walk."""
    h = q.get("held_returns") or {}
    pairs_fail = h.get("pairs", 0) >= FEW_PAIRS and h["good"] < GOOD_SHARE
    return bool(q["verdict"] == "fail" and q.get("breaks") and not (q.get("cannot_pass") or q.get("jumps") or pairs_fail))


def worst_minute(misses):
    """The minute of the walk in which most kept-back pairs miss, as 6:00 to 7:00. misses: the two seconds of each."""
    if not len(misses):
        return None
    m = int(np.bincount(np.concatenate([np.unique(e) for e in np.asarray(misses, float) // 60]).astype(int)).argmax())
    return f"{m}:00 to {m + 1}:00"


def s_last(clip):
    return np.load(Path(clip) / "features.npz")["k"][-1] / 24


def held_rays(clip, a, b):
    """Matches of a held pair, from shared features, verified without gyro."""
    return held_matches(str(clip))[f"{a}-{b}"]


@lru_cache(maxsize=2)  # by folder: a second solve in the same process keeps other pairs back
def held_matches(clip):
    p = Path(clip) / "held_matches.npz"
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    z = np.load(Path(clip) / "features.npz")
    z = {k: z[k] for k in z.files}
    u = lambda i: (lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6))(
        z["desc"][z["off"][i] : z["off"][i + 1]].astype(np.float32)
    )
    ry = lambda i: rays(z["xy"][z["off"][i] : z["off"][i + 1]].astype(float), 1600)
    s, rows, h, _ = audit.held(clip)
    found = {}
    for x in rows[h]:
        i, j = int(x[0]), int(x[1])
        m = best(u(i), u(j))
        P, Q = ry(i)[m[:, 0]], ry(j)[m[:, 1]]
        v = verify(P, Q, i * 10007 + j)
        found[f"{i}-{j}"] = np.stack([P[v["in"]], Q[v["in"]]])
    np.savez(p, **found)
    return found


def lk_dirs(clip):
    """Direction over the first 0.25 s of each second from LK on image faces, no gyro. Cached."""
    p = Path(clip) / "lk_dirs.npz"
    if p.exists():
        z = np.load(p)
        return list(zip(z["k"].tolist(), z["t"], z["s"]))
    fc = Faces(480)
    K = np.load(Path(clip) / "carried.npz")["keep"]
    o = []
    cv2.setNumThreads(2)
    for a in range(6, len(K) * 6 - 30, 24):
        A, B = grey(clip, a), grey(clip, a + 6)
        mk = [
            (z > 127).astype(np.uint8) * 255
            for z in fc.sample(cv2.resize(K[a // 6].astype(np.uint8) * 255, (1600, 800), interpolation=cv2.INTER_NEAREST))
        ]
        p_, q_ = track(fc, fc.sample(A), fc.sample(B), 150, 21, 0.3, mk)
        if len(p_) < 60:
            continue
        Ri, _ = rotation(q_, p_)
        f = epifit(p_, q_, Ri, iters=15)
        if f["sign"] > 0.85 and np.degrees(np.sqrt(np.trace(f["cov"][3:, 3:]))) < 2:
            o.append((a - 6, f["t"], f["sign"]))
    np.savez(p, k=[x[0] for x in o], t=[x[1] for x in o], s=[x[2] for x in o])
    return o


def check(clip, folder):
    """The judgement of a path. Where only the number of kept-back pairs around a weak place is missing, a second solve gives them."""
    r = measure(clip, folder)
    if r["verdict"] == "fail" and r.get("ask_more_pairs") and (r["held_returns"]["good"] or 0) >= GOOD_SHARE:
        r["place_test"] = second_solve(clip, folder)
        r["weak_place"] = r["place_test"]["holds"]
        r.update(verdict(clip, r, int((~np.load(Path(folder) / "model.npz")["placed"]).sum())))
        write(r, folder)
    return r


def write(r, folder):
    (Path(folder) / "score.json").write_text(json.dumps(r, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


if __name__ == "__main__":
    r = check(sys.argv[1], sys.argv[2])
    print("result:", r["verdict"], "; ".join(r["reasons"]) or "all checks passed", flush=True)
