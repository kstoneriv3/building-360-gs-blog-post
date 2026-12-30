"""Several walks of one place, each solved alone, become one model. Usage: python -m x5splat.path.join WORK search | place | solve OUT

WORK/walks.json names the walks. No step starts from random positions.
search  every 2nd second of one walk against every 2nd second of every other. No guess of the placement is used
place   one heading, size and shift per pair of walks, voted by matched 3D points with gravity as "up". Writes placed.json: what was found, or why not
solve   more links near the placed paths, then one bundle adjustment of all walks from there, with every walk's own gyro, gravity, flow and motion rule
A fifth of the found places is held back. Only join_check.py uses them.

Ticks of the joined model: tick of the walk + its offset (see offsets()). So every photo has its own number, and the joined work folder looks like that of one walk."""

import ctypes
import itertools
import json
import os
import pickle
import sqlite3
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .. import features
from ..camera.sfm_io import PAIR_BASE, frame_of, read_views
from ..clock import TICKS
from . import audit, extra_points, loops
from . import pipeline as pl
from .geom import angdeg, epifit, expm, rays, unit
from .imu import corr_of
from .matchlib import best, cover, verify
from .pipeline import Run, pmap
from .run import write_model
from .smooth import keep_size, link_error, smooth_priors
from .solver import Priors, residuals
from .stages import moved, refine, tracks
from .workers import Pool, single

FOUND = 30  # matches of a place that two walks share
NEAR = 0.06  # a matched 3D point agrees with a placement if it misses by less than this share of its distance ...
DOUBT = np.radians(1.0)  # ... and than its own error, if its walk is wrong by this angle between the photos that see it
AGREES, AGAINST = 0.3, 0.1  # share of a link's points that must agree with the placement, or at most may, to count for or against it
LEAST_LINKS, RIVAL = 5, 3  # a placement needs so many links that agree, and so many times those of the best other placement
STRONG, CELLS = 40, 10  # matches and covered parts of the sphere of a link in the solve
TURN, MISS = 6.0, 0.5  # degrees: a link may differ from the placed path, and from the solved one
GAP = 10 * TICKS  # empty ticks between two walks
SEED = 20261223  # of the places held back


# ---------------------------------------------------------------- what the walks are
def walks(work):
    return json.loads((Path(work) / "walks.json").read_text())


def offsets(ticks):
    """First tick of each walk in the joined model: whole seconds stay whole seconds."""
    return [int(q) for q in np.cumsum([0] + [-(-n // TICKS) * TICKS + GAP for n in ticks])[:-1]]


def photo_name(walk, tick):
    return f"walk{walk + 1}-frame_{tick:08d}.jpg"


def load_walk(work, path, scratch):
    """A finished walk with everything that its last solve used."""
    r, path = Run(str(work), 0, Path(scratch)), Path(path)
    z, sheet = np.load(path / "model.npz"), json.loads((path / "sheet.json").read_text())
    if len(z["k"]) != r.n or (z["k"] != r.k).any():
        raise SystemExit(f"{path} was made from other pictures than {work}")
    if "lens_m" in z:
        raise SystemExit("Walks are joined with one lens centre: lens_distance_mm=0")
    if r.on.gyro:
        c = next(s for s in sheet["steps"] if s["step"] == "2 gyro calibration")
        r.I.set(corr_of(r.clip), np.radians(c["offset_deg_s"]), expm(np.radians(c["axis_tilt_deg"])), 1.0)
    if r.on.gyro_everywhere:
        r.heldblock[:] = False  # as in the last solve of the walk; its check was made before
    for name, v in read_views(path).items():  # rays after the fine correction
        r.ray[r.F(np.searchsorted(r.k, frame_of(name)))] = rays(v.xy - 0.5, 1600)
    r.R, r.C, r.placed = z["R"].copy(), z["C"].copy(), z["placed"]
    db = sqlite3.connect(f"file:{path / 'matches.db'}?mode=ro&immutable=1", uri=True)
    for pair, n, data in db.execute("SELECT pair_id, rows, data FROM two_view_geometries"):
        i, j = pair // PAIR_BASE - 1, pair % PAIR_BASE - 1
        m = np.frombuffer(data, np.uint32).reshape(n, 2).astype(int)
        t = r.R[i].T @ (r.C[j] - r.C[i])
        r.E[i, j] = link(r, i, j, m, r.R[i].T @ r.R[j], t if np.linalg.norm(t) > 1e-9 else None)
    db.close()
    r.LM = np.full((r.off[-1], 3), np.nan)  # 3D point of every feature
    r.LM[z["feat"]] = z["X"][np.repeat(np.arange(len(z["X"])), np.diff(z["off"]))]
    r.open = np.full((r.off[-1], 3, 3), np.nan, np.float32)  # how far every point can move, per radian squared
    r.open[z["feat"]] = left_open(r.C, z["X"], z["off"], z["cam"])[np.repeat(np.arange(len(z["X"])), np.diff(z["off"]))]
    r.step = step_of(r.C, r.s)
    return r


def left_open(C, X, off, cam):
    """What the photos of a point leave open about its place: a covariance for an error of one radian. A far point seen from a short way
    can move far along the view and hardly across it. The error is taken as shared by all its photos, as when the path bends a little,
    so more photos do not make a point more certain; a longer way between them does."""
    point, photos = np.repeat(np.arange(len(X)), np.diff(off)), np.diff(off)
    v = X[point] - C[cam]
    d2 = (v**2).sum(1)[:, None, None]
    across = (np.eye(3) - v[:, :, None] * v[:, None] / d2) / d2
    A = np.stack([np.bincount(point, a, minlength=len(X)) for a in across.reshape(-1, 9).T], 1).reshape(-1, 3, 3) / photos[:, None, None]
    return np.linalg.inv(A + 1e-9 * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(3))


def link(r, i, j, m, R, t):
    e = epifit(r.ray[r.F(i)][m[:, 0]], r.ray[r.F(j)][m[:, 1]], R, t, scale=np.radians(0.2))
    return dict(m=m, R=e["R"], t=e["t"], n=len(m), sign=e["sign"], sigt=float(np.degrees(np.sqrt(np.trace(e["cov"][3:, 3:])))), cells=99)


def step_of(C, s):
    """The way usually walked in one second."""
    return float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1) / np.diff(s)))


# ---------------------------------------------------------------- search
FEATURES = None  # of the two walks; the worker processes share them


def descriptors(z, i, n=None):
    x = z["desc"][z["off"][i] : z["off"][i + 1]][:n].astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def search_row(a):
    """One picture of the first walk against pictures of the second. A strict test on the strongest features comes first (as in audit.py)."""
    i, js = a
    A, B = FEATURES
    strongest, out, full = descriptors(A, i, 1000), [], None
    for j in js:
        if len(best(strongest, descriptors(B, j, 1000), 0.65)) < 12:
            continue
        full = descriptors(A, i) if full is None else full
        m = best(full, descriptors(B, j))
        p, q = rays(A["xy"][A["off"][i] :][m[:, 0]], 1600), rays(B["xy"][B["off"][j] :][m[:, 1]], 1600)
        v = verify(p, q, seed=i * 10007 + j)
        if v and v["in"].sum() >= FOUND:
            g = v["in"]
            out.append(
                dict(i=int(i), j=int(j), m=m[g], R=v["R"], t=v["t"], n=int(g.sum()), sign=v["sign"], cells=min(cover(p[g]), cover(q[g])))
            )
    return out


def search(work):
    global FEATURES
    W, found = walks(work), Path(work) / "found"
    found.mkdir(exist_ok=True)
    threads_that_fit(work, 1)  # nothing is searched for walks that cannot be joined here
    kinds = {str(np.load(Path(w["work"]) / "features.npz").get("descriptor", "")) for w in W}
    kinds = {features.SPHERE if k == features.SPHERE_CPU else k for k in kinds}  # the same points, made on the card or on the processor
    if len(kinds) > 1:
        raise SystemExit(
            f"The picture details of the walks are of different kinds ({', '.join(sorted(kinds))}) and cannot be compared. Choose one kind for all of them: --set descriptor=views_cpu"
        )
    for a, b in itertools.combinations(range(len(W)), 2):
        out = found / f"{a}-{b}.pkl"
        if out.exists():
            continue
        FEATURES = [audit.load(W[q]["work"]) for q in (a, b)]
        ia, ib = [np.flatnonzero(z["k"] % (2 * TICKS) == 0) for z in FEATURES]
        with Pool(init=single) as pool:
            r = [x for y in pool.imap_unordered(search_row, [(i, ib) for i in ia], 1) for x in y]
        write(out, sorted(r, key=lambda x: (x["i"], x["j"])))
        print(
            f"walks {a + 1} and {b + 1}: {len(ia) * len(ib)} pairs of pictures tested, {len(r)} found, {sum(x['n'] >= 60 for x in r)} with 60 matches or more",
            flush=True,
        )


def write(path, x):
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(x, 4))
    os.replace(part, path)


def read(path):
    return pickle.loads(Path(path).read_bytes())


# ---------------------------------------------------------------- place
def heading(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def put(T, Q):
    """Points of the second walk in the first: T is size, heading, shift."""
    return T[0] * Q @ heading(T[1]).T + T[2]


def inverse(T):
    return 1 / T[0], -T[1], -heading(-T[1]) @ T[2] / T[0]


def chain(S, T):
    return S[0] * T[0], S[1] + T[1], S[0] * heading(S[1]) @ T[2] + S[2]


def similar(P, Q, w):
    """Size, heading and shift that bring Q to P, by weighted least squares. Both have z up."""
    w = w / w.sum()
    p0, q0 = w @ P, w @ Q
    p, q = P - p0, Q - q0
    a = np.arctan2((w * (q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0])).sum(), (w * (q[:, 0] * p[:, 0] + q[:, 1] * p[:, 1])).sum())
    s = max((w * (p * (q @ heading(a).T)).sum(1)).sum() / max((w * (q**2).sum(1)).sum(), 1e-12), 1e-6)
    return s, a, p0 - s * heading(a) @ q0


@dataclass
class Points:
    """Pairs of 3D points behind the matches: in the first walk and in the second."""

    P: np.ndarray
    Q: np.ndarray
    open_P: np.ndarray  # what the own walk leaves open about each point, see left_open()
    open_Q: np.ndarray
    distance: np.ndarray  # from the photo of the first walk
    distance_Q: np.ndarray  # from the photo of the second walk, in its own size
    link: np.ndarray  # the link each pair comes from

    def of(self, which):
        return Points(*[getattr(self, f.name)[which] for f in fields(self)])

    def miss(self, T):
        """How far each pair is apart under a placement, in units of what is allowed: 1 is the limit."""
        e, Z = self.P - put(T, self.Q), heading(T[1])
        allowed = (NEAR * self.distance)[:, None, None] ** 2 * np.eye(3) + DOUBT**2 * (self.open_P + T[0] ** 2 * Z @ self.open_Q @ Z.T)
        return np.sqrt(np.einsum("ni,ni->n", e, np.linalg.solve(allowed, e[:, :, None])[:, :, 0]))

    def sure(self):
        """Weight of each pair: 1 for well measured points, near 0 for points whose distance is hardly known."""
        own = [np.trace(o, axis1=1, axis2=2) / d**2 for o, d in ((self.open_P, self.distance), (self.open_Q, self.distance_Q))]
        return NEAR**2 / (NEAR**2 + DOUBT**2 * (own[0] + own[1]))


def fit(p, tries=4000):
    """The placement that most points agree with, and which agree. One busy link does not drown the others, and well measured points decide:
    the search counts them with their weight and allows no more than NEAR. Then every point is judged with its own error."""
    g, r = np.random.default_rng(0), np.unique(p.link, return_inverse=True)[1]
    share, members = p.sure() / np.bincount(r)[r] ** 0.5, [np.flatnonzero(r == q) for q in range(r.max() + 1)]
    most, T = 0, None
    for _ in range(tries):
        m = members[g.integers(len(members))]
        if len(m) < 4:
            continue
        x = g.choice(m, 3, replace=False)
        t = similar(p.P[x], p.Q[x], np.ones(3))
        if 0.1 < t[0] < 10 and (c := (share * (np.linalg.norm(p.P - put(t, p.Q), axis=1) < NEAR * p.distance)).sum()) > most:
            most, T = c, t
    if T is None:
        return None, np.zeros(len(p.P), bool)
    for _ in range(20):
        T = similar(p.P, p.Q, share / p.distance**2 / (1 + (2 * p.miss(T)) ** 2) ** 2)
    return T, p.miss(T) < 1


def points(A, B, links):
    out = []
    for x, l in enumerate(links):
        a, b = A.off[l["i"]] + l["m"][:, 0], B.off[l["j"]] + l["m"][:, 1]
        k = np.isfinite(A.LM[a]).all(1) & np.isfinite(B.LM[b]).all(1)
        a, b = a[k], b[k]
        far = [np.linalg.norm(W.LM[n] - W.C[c], axis=1) for W, n, c in ((A, a, l["i"]), (B, b, l["j"]))]
        out.append((A.LM[a], B.LM[b], A.open[a], B.open[b], *far, np.full(len(a), x)))
    return Points(*[np.concatenate(v) for v in zip(*out)])


def held_back(links, A, B):
    """Found places in blocks of 20 by 20 seconds; a random fifth of the blocks is held back."""
    if not links:
        return np.zeros(0, bool)
    q = np.array([[A.s[l["i"]] // 20, B.s[l["j"]] // 20] for l in links])
    b = np.unique(q, axis=0, return_inverse=True)[1].ravel()
    return (np.random.default_rng(SEED).random(b.max() + 1) < 0.2)[b]


def shares(ok, g, n):
    """Share of each link's points that agree; nan with fewer than 5 points."""
    c = np.bincount(g, minlength=n)
    return np.where(c >= 5, np.bincount(g, ok, minlength=n) / np.maximum(c, 1), np.nan)


def place_pair(A, B, links):
    """The placement of walk B in walk A, with its evidence. links: without those held back."""
    out = dict(links=len(links), agree=0, against=0, rival=0, lean=None, drift=1.0, T=None)
    if len(links) < LEAST_LINKS:
        return out
    p = points(A, B, links)
    if len(p.P) < 4:
        return out
    g = p.link
    T, ok = fit(p)
    if T is None:
        return out
    q = shares(ok, g, len(links))
    good = q > AGREES
    rest = np.isin(g, np.flatnonzero(~good))  # is there a second placement, from the links that do not agree?
    rival = 0
    if rest.sum() > 20:
        ok2 = fit(p.of(rest))[1]
        rival = int((shares(ok2, g[rest], len(links)) > AGREES).sum())
    tilt = np.array([np.degrees(np.arccos(np.clip((A.R[l["i"]] @ l["R"] @ B.R[l["j"]].T)[2, 2], -1, 1))) for l in links])
    # The lean counts only links that agree: a false link between look-alike places leans by any amount.
    out.update(
        T=T, agree=int(good.sum()), against=int((q < AGAINST).sum()), rival=rival, lean=float(np.median(tilt[good])) if good.any() else None
    )
    # The same fit in pieces of 40 seconds: how far may the two paths drift apart?
    piece = np.array([[A.s[links[x]["i"]] // 40, B.s[links[x]["j"]] // 40] for x in g])
    for one in np.unique(piece, axis=0):
        m = (piece == one).all(1)
        if m.sum() < 60:
            continue
        t, k = fit(p.of(m), 600)
        if k.sum() < 100:
            continue
        c = B.C[np.unique([links[x]["j"] for x in g[m]])].mean(0)
        out["drift"] = max(out["drift"], float(np.linalg.norm(put(t, c) - put(T, c)) / A.step))
    return out


def tree(pairs, n):
    """Placement of every walk in the first one, strongest pair first. Walks that nothing holds are missing."""
    T = {0: (1.0, 0.0, np.zeros(3))}
    while len(T) < n:
        k = [
            (o["agree"], e)
            for e, o in pairs.items()
            if (e[0] in T) != (e[1] in T) and o["agree"] >= LEAST_LINKS and o["agree"] > RIVAL * o["rival"]
        ]
        if not k:
            break
        a, b = max(k)[1]
        if a in T:
            T[b] = chain(T[a], pairs[a, b]["T"])
        else:
            T[a] = chain(T[b], inverse(pairs[a, b]["T"]))
    return T


def load_all(work):
    return [load_walk(w["work"], w["path"], Path(work) / "walks" / str(n + 1)) for n, w in enumerate(walks(work))]


def place(work):
    work = Path(work)
    V, pairs = load_all(work), {}
    for a, b in itertools.combinations(range(len(V)), 2):
        links = read(work / "found" / f"{a}-{b}.pkl")
        o = pairs[a, b] = place_pair(V[a], V[b], [l for l, h in zip(links, held_back(links, V[a], V[b])) if not h])
        print(
            f"walks {a + 1} and {b + 1}: {o['links']} links, {o['agree']} agree with one placement, {o['against']} against it, {o['rival']} with the best other one, lean {o['lean']}",
            flush=True,
        )
    T = tree(pairs, len(V))
    write(work / "placed.pkl", dict(T=T, pairs=pairs))
    left = [n + 1 for n in range(len(V)) if n not in T]
    why = [f"walk {n} could not be placed in the others: too few places that both saw, or two placements fit about as well" for n in left]
    (work / "placed.json").write_text(
        json.dumps(
            dict(refused=why, pairs={f"{a + 1}-{b + 1}": {k: v for k, v in o.items() if k != "T"} for (a, b), o in pairs.items()}), indent=1
        )
    )


# ---------------------------------------------------------------- one object that holds all walks
class Together:
    def __init__(r, V, T):
        """V: walks. T: their placements."""
        r.w, r.on, r.seed, r.E = V, V[0].on, 0, {}
        r.at = np.r_[0, np.cumsum([x.n for x in V])]
        first = np.r_[0, np.cumsum([x.off[-1] for x in V])]
        r.n, r.off = int(r.at[-1]), np.r_[0, np.concatenate([x.off[1:] + f for x, f in zip(V, first)])]
        r.ray, r.desc, r.k, r.s = [np.concatenate([getattr(x, name) for x in V]) for name in ("ray", "desc", "k", "s")]
        r.walk = np.repeat(np.arange(len(V)), [x.n for x in V])
        r.clear = np.ones(r.off[-1], bool)
        for x, a in zip(V, r.at):
            r.E.update({(i + int(a), j + int(a)): d for (i, j), d in x.E.items()})
        r.R = np.concatenate([heading(T[n][1]) @ x.R for n, x in enumerate(V)])
        r.C, r.LM = [np.concatenate([put(T[n], getattr(x, name)) for n, x in enumerate(V)]) for name in ("C", "LM")]
        r.step = float(np.median([T[n][0] * x.step for n, x in enumerate(V)]))
        for x in V:  # held once is enough
            x.desc = x.raw = x.ray = x.xy = x.LM = x.open = None

    F, u = Run.F, Run.u


def priors(r, C):
    """Every walk's own gyro, gravity, flow and motion terms, as in its own solve."""
    each, z = [smooth_priors(x, C[a:b]) for x, a, b in zip(r.w, r.at[:-1], r.at[1:])], Priors()
    z.huber = {"v", "d", "s"}
    for name, cameras in (("rel", 2), ("grav", 1), ("dirs", 2), ("speed", 2), ("vel", 3)):  # the first fields are numbers of cameras
        q = [(w, getattr(p, name)) for w, p in enumerate(each) if getattr(p, name) is not None and len(getattr(p, name)[0])]
        if q:
            columns = range(4 if name == "speed" else 7 if name == "vel" else len(q[0][1]))
            setattr(z, name, tuple(np.concatenate([v[u] + r.at[w] if u < cameras else v[u] for w, v in q]) for u in columns))
            if name == "speed":  # each walk has its own size of the flow
                z.speed = (*z.speed, np.repeat(np.arange(len(q)), [len(v[0]) for _, v in q]))
    return z if z.vel is None else keep_size(z, C, r.on.size_block_s, r.s, r.walk)


def more_links(r, pairs, found):
    """Matches near the placed paths. A link must fit them in turn and position. Returns the links, and the found places held back."""
    base, cand, held = np.flatnonzero(r.k % TICKS == 0), set(), []
    for (a, b), links in found.items():
        for l, h in zip(links, held_back(links, r.w[a], r.w[b])):
            e = l["i"] + int(r.at[a]), l["j"] + int(r.at[b])
            held.append((*e, l["n"], l["m"])) if h else cand.add(e)
    for i in base:
        for w in range(r.walk[i] + 1, len(r.w)):
            g = base[r.walk[base] == w]
            d = np.linalg.norm(r.C[g] - r.C[i], axis=1)
            near = np.argsort(d)[:6]
            cand |= {(int(i), int(j)) for j in g[near][d[near] < 6 * r.step]}
    if held:  # nothing within 2 seconds of a held place is used
        clock = lambda e: (r.walk[e[0]] * 1e5 + r.s[e[0]], r.walk[e[1]] * 1e5 + r.s[e[1]])
        far = cKDTree([clock(h) for h in held])
        cand = {e for e in cand if not np.isfinite(far.query(clock(e), distance_upper_bound=2.01, p=np.inf)[0])}
    pl.RUN, links, why = r, {}, dict.fromkeys(("used", "few matches", "turn", "no distance", "position"), 0)
    for (i, j), d in pmap(loops.k_pair, [(e, r.R[e[0]].T @ r.R[e[1]], 5.0) for e in sorted(cand)]):
        if d is None or d["n"] < STRONG or d["cells"] < CELLS:
            why["few matches"] += 1
            continue
        if angdeg(d["R"].T @ r.R[i].T @ r.R[j]) > TURN:
            why["turn"] += 1
            continue
        miss, ahead = [], r.R[i].T @ (r.C[j] - r.C[i])
        for a, b, R, m in ((i, j, d["R"], d["m"]), (j, i, d["R"].T, d["m"][:, ::-1])):
            z = loops.place(dict(R=R), None, r.ray[r.F(b)][m[:, 1]], (r.LM[r.off[a] + m[:, 0]] - r.C[a]) @ r.R[a])
            if z and z[1] >= 10:
                miss.append(np.linalg.norm((z[0] if a == i else -(d["R"] @ z[0])) - ahead) / r.step)
        kind = "no distance" if not miss else "position" if min(miss) > 2 * pairs[r.walk[i], r.walk[j]]["drift"] + 1 else "used"
        why[kind] += 1
        if kind == "used":
            links[i, j] = d
    print(f"links between walks: {len(cand)} tested, {why}; {len(held)} places held back", flush=True)
    return links, held


# ---------------------------------------------------------------- solve
def memory(photos, features, threads):
    """Main memory of the solve in GB: every thread of the solver (native/ba_lens.cpp) fills its own square matrix of 6 rows per photo, and 0.5 KB
    per feature. Measured with 4 threads, 2,654 photos and 8.0 million features: 10.8, 11.3 and 11.8; this gives 12.1."""
    return threads * (6 * photos) ** 2 * 8 / 1e9 + 0.5 * features / 1e6


def threads_that_fit(work, most, info="/proc/meminfo"):
    """How many threads the solve may use in the memory that is free now. Stops if one is too many: better now than after an hour."""
    have = {l.split(":")[0]: int(l.split()[1]) * 1024 / 1e9 for l in Path(info).read_text().splitlines()}
    size = [np.load(Path(w["work"]) / "features.npz")["off"] for w in walks(work)]
    need = [memory(sum(len(x) - 1 for x in size), sum(int(x[-1]) for x in size), n) for n in range(1, most + 1)]
    fit = sum(x <= have["MemAvailable"] for x in need)
    if not fit:
        raise SystemExit(
            f"Joining these walks needs about {need[0]:.0f} GB of main memory. This computer has {have['MemTotal']:.0f} GB, of which {have['MemAvailable']:.0f} are free. If closing other programs is not enough, join fewer or shorter walks"
        )
    if fit < most:
        print(
            f"{fit} instead of {most} threads for the solve: with {most} it would need about {need[-1]:.0f} GB of main memory", flush=True
        )
    return fit


def adjust(r, links, state):
    """Bundle adjustment with tighter and tighter limits. Links that end up against the result are taken out and it is solved again, at most twice.
    A stopped solve goes on after the last finished limit."""
    near = sorted(r.E)
    q0 = n0 = 0
    R, C = r.R, r.C
    if state.exists():
        z = read(state)
        q0, n0, R, C, links = z["round"], z["limit"], z["R"], z["C"], {e: links[e] for e in z["links"]}
        print(f"going on from round {q0 + 1}, limit {n0 + 1}", flush=True)
    r.E.update(links)
    for q in range(q0, 3):
        T, _ = tracks(r, near + sorted(links))
        limits = (3.0, 1.5, 0.6, 0.3) if q == 0 else (0.6, 0.3)
        for n, limit in enumerate(limits):
            if q == q0 and n < n0:
                continue
            before = C
            R, C, U, X, log = refine(r, T, R, C, priors(r, C), ((limit, 0),), 10)
            print(
                f"round {q + 1}, limit {limit}: {U.n} points, {log[-1]['iterations']} iterations, moved at most {moved(before, C).max():.2f} steps",
                flush=True,
            )
            if n + 1 < len(limits):
                write(state, dict(round=q, limit=n + 1, R=R, C=C, links=sorted(links)))
        bad = [e for e in links if link_error(r, e, R, C) > MISS]
        print(f"round {q + 1}: {len(bad)} of {len(links)} links between walks go against the result", flush=True)
        if not bad:
            break
        for e in bad:
            del links[e]
        if q < 2:
            write(state, dict(round=q + 1, limit=0, R=R, C=C, links=sorted(links)))
    return R, C, U, X, near + sorted(links), links


def held_errors(r, held, R, C):
    """Median error in degrees of every place held back: rows of first camera, second camera, matches, error."""
    out = []
    for i, j, n, m in held:
        d = link_error_of(r.ray[r.F(i)][m[:, 0]] @ R[i].T, r.ray[r.F(j)][m[:, 1]] @ R[j].T, C[j] - C[i])
        out.append((i, j, n, d))
    return np.array(out, float).reshape(-1, 4)


def link_error_of(p, q, t):
    t, n = unit(t), np.cross(p, q)
    return float(np.degrees(np.median(abs(n @ t) / (np.sqrt((np.cross(t, p) ** 2).sum(1) + (np.cross(t, q) ** 2).sum(1)) + 1e-6))))


def work_folder(work, W, start):
    """The joined work folder, for the stages that follow: photos, masks and depth of all walks under the ticks of the joined model."""
    work = Path(work)
    for d in ("f4", "turns", "wide", "masks", "people_splat", "depth"):
        (work / d).mkdir(exist_ok=True)
        for w, a in zip(W, start):
            for p in (Path(w["work"]) / d).glob("frame_*"):
                tick, rest = p.name[6:].split(".", 1)
                here = work / d / f"frame_{int(tick) + a:08d}.{rest}"
                if tick.isdigit() and not here.is_symlink():
                    here.symlink_to(os.path.relpath(p.resolve(), here.parent.resolve()))
    down = np.tile([0.0, 1.0, 0.0], (start[-1] + W[-1]["ticks"], 1))
    bad = {name: [] for name in ("refused", "missing")}
    seam = None
    for w, a in zip(W, start):
        q, d = Path(w["work"]), np.load(Path(w["work"]) / "down.npy")
        down[a : a + len(d)] = d
        z = json.loads((q / "refused_masks.json").read_text())
        for name in bad:
            bad[name] += [k + a for k in z[name]]
        s = pl.cv2.imread(str(q / "seam.png"), 0) > 127
        seam = s if seam is None else seam & s  # the edges between the lenses of every walk
    np.save(work / "down.npy", down)
    (work / "refused_masks.json").write_text(json.dumps(bad))
    pl.cv2.imwrite(str(work / "seam.png"), seam.astype(np.uint8) * 255)


def save(r, W, start, work, out, R, C, U, X, edges, links, held):
    placed = np.bincount(U.cam, minlength=r.n) >= 15
    for n, x in enumerate(r.w):
        placed[r.walk == n] &= x.placed
    k = r.k + np.array(start)[r.walk]
    names = [photo_name(w, t) for w, t in zip(r.walk, r.k)]
    np.savez_compressed(
        out / "model.npz",
        k=k,
        R=R,
        C=C,
        placed=placed,
        X=X,
        off=U.off,
        cam=U.cam,
        feat=U.feat,
        b=U.b.astype(np.float32),
        walk=r.walk,
        walk_tick=r.k,
        R0=r.R,
        C0=r.C,
        held=held_errors(r, held, R, C),
        links=np.array(sorted(links)).reshape(-1, 2),
    )
    write_model(r, out, R, C, U, placed, edges, names)
    (out / "photos.csv").write_text(
        "photo in the splat,photo in images.bin,video,second\n"
        + "".join(f"frame_{a:08d}.jpg,{b},{Path(W[w]['video']).name},{t / TICKS:.3f}\n" for a, b, w, t in zip(k, names, r.walk, r.k))
    )
    np.savez(work / "features.npz", k=k, off=r.off)
    at = dict(zip(names, k))
    extra_points.build(str(work), out, at.get)


def solve(work, out):
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    W, placed = walks(work), read(work / "placed.pkl")
    start = offsets([w["ticks"] for w in W])
    openmp = ctypes.CDLL("libgomp.so.1")  # the solver's threads; those of the linear algebra library stay
    openmp.omp_set_num_threads(threads_that_fit(work, openmp.omp_get_max_threads()))
    V = load_all(work)
    r = Together(V, placed["T"])
    state, saved = out / "state.pkl", out / "links.pkl"
    if not saved.exists():
        write(saved, more_links(r, placed["pairs"], {e: read(work / "found" / f"{e[0]}-{e[1]}.pkl") for e in placed["pairs"]}))
    links, held = read(saved)
    R, C, U, X, edges, links = adjust(r, links, state)
    print(f"{U.n} points, median error {np.degrees(np.median(residuals(U, R, C, X))):.4f} degrees", flush=True)
    work_folder(work, W, start)
    save(r, W, start, work, out, R, C, U, X, edges, links, held)
    for p in (state, saved):
        p.unlink(missing_ok=True)


if __name__ == "__main__":
    {"search": search, "place": place, "solve": solve}[sys.argv[2]](sys.argv[1], *sys.argv[3:])
