"""Return links: places that are near in the path, by its own uncertainty, or that look alike. Every link must agree with the path in rotation and position."""

import zlib

import cv2
import numpy as np

from . import pipeline as pl
from .geom import angdeg, logm, unit, vecdeg
from .matchlib import best, cover, verify
from .pipeline import D2, pmap
from .solver import residuals, triangulate
from .stages import perturb, priors, rotavg, tracks

MINGAP = 15.0


def usable(r, i):
    """Features of frame i that the return-link search may use, as numbers within the frame: all, except those in the sky."""
    return np.flatnonzero(r.clear[r.F(i)])


def whole(r, i, j, m):
    """Matches between usable features, renumbered to all features of the two frames."""
    return np.stack([usable(r, i)[m[:, 0]], usable(r, j)[m[:, 1]]], 1).astype(m.dtype)


def vlad(r, words=64):
    """Whitened VLAD of the SIFT descriptors, vocabulary from this clip."""
    rg = np.random.default_rng(1)
    ok_ = np.flatnonzero(r.clear)
    f = rg.choice(ok_, min(60000, len(ok_)), replace=False)
    X = r.desc[np.sort(f)].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    cv2.setRNGSeed(1)
    _, _, V = cv2.kmeans(X, words, None, (3, 15, 1e-3), 1, cv2.KMEANS_PP_CENTERS)
    O = np.zeros((r.n, words * 128), np.float32)
    for i in range(r.n):
        x = r.u(i)[usable(r, i)]
        if not len(x):
            continue
        a = (x @ V.T - 0.5 * (V**2).sum(1)).argmax(1)
        v = np.zeros((words, 128), np.float32)
        np.add.at(v, a, x - V[a])
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        O[i] = v.ravel() / (np.linalg.norm(v) + 1e-6)
    O -= O.mean(0)
    u, s, _ = np.linalg.svd(O, full_matrices=False)
    m = min(256, r.n - 1)
    o = u[:, :m] * np.sqrt(s[:m])
    return unit(o)


def similar(r, top):
    if not hasattr(r, "sim"):
        v = vlad(r)
        r.sim = v @ v.T
        r.sim[abs(r.s[:, None] - r.s[None]) < MINGAP] = -1
    b = r.base
    S_ = r.sim[np.ix_(b, b)]
    o = np.argsort(-S_, 1)[:, :top]
    return {tuple(sorted((int(b[i]), int(b[j])))) for i in range(len(b)) for j in o[i] if S_[i, j] > 0}


def allowed(r, pairs):
    p = np.array(sorted(pairs)).reshape(-1, 2)
    if not len(p):
        return []
    ok = ~r.ban(r.s[p[:, 0]], r.s[p[:, 1]]) & (abs(r.s[p[:, 0]] - r.s[p[:, 1]]) >= MINGAP)
    return [tuple(x) for x in p[ok].tolist()]


def uncertainty(r, C, loops):
    """Position and rotation standard deviation between every two frames: rotation and scale errors that build up along the links, cut by accepted loops."""
    n = r.n
    dt = np.diff(r.s)
    m = np.array([max(sum(r.E[e]["n"] for e in ((a, a + 1),) if r.E.get(e)), 1) for a in range(n - 1)])
    th = D2(0.12 if r.on.gyro else 0.4) ** 2 * dt
    sc = np.clip(0.5 / np.sqrt(m), 0.015, 0.5) ** 2
    w = th + sc
    W = np.r_[0, np.cumsum(w)]
    mid = 0.5 * (C[1:] + C[:-1])
    WC = np.concatenate([np.zeros((1, 3)), np.cumsum(w[:, None] * mid, 0)])
    WW = np.r_[0, np.cumsum(w * (mid**2).sum(1))]
    loc = np.r_[0, np.cumsum((0.05 * np.linalg.norm(np.diff(C, axis=0), axis=1)) ** 2)]

    def V(ref):
        return np.abs(
            (ref**2).sum(1)[:, None] * (W[None] - W[:, None]) - 2 * (ref @ WC.T - (ref * WC).sum(1)[:, None]) + WW[None] - WW[:, None]
        )

    v = V(C)
    v = np.minimum(v, v.T) + abs(loc[None] - loc[:, None])
    T_ = np.r_[0, np.cumsum(th)]
    h = abs(T_[None] - T_[:, None]) + D2(0.3) ** 2
    if loops:
        l = sorted(loops, key=lambda e: -r.E[e]["n"])
        pick = []
        for e in l:
            if all(max(abs(r.s[e[0]] - r.s[f[0]]), abs(r.s[e[1]] - r.s[f[1]])) > 6 for f in pick):
                pick.append(e)
        eps = (np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)) * 0.3) ** 2
        for _ in range(2):
            for a, b in pick[:250]:
                for x, y in ((a, b), (b, a)):
                    v = np.minimum(v, v[:, x : x + 1] + eps + v[y : y + 1])
                    h = np.minimum(h, h[:, x : x + 1] + D2(0.3) ** 2 + h[y : y + 1])
    return np.sqrt(v), np.sqrt(h)


def landmarks(r, U, X):
    L_ = np.full((r.off[-1], 3), np.nan)
    L_[U.feat] = X[U.pt()]
    return L_


def place(d, p_i, q, Xi):
    """Centre of camera j in the frame of camera i, with scale, from i's landmarks and the matched rays."""
    g = np.isfinite(Xi).all(1)
    if g.sum() < 10:
        return None
    x, u = Xi[g], q[g] @ d["R"].T
    w = np.ones(len(x))
    P_ = np.eye(3) - u[:, :, None] * u[:, None]
    for _ in range(15):
        c = np.linalg.solve(np.einsum("n,nij->ij", w, P_) + 1e-12 * np.eye(3), np.einsum("n,nij,nj->i", w, P_, x))
        v = x - c
        ds = np.linalg.norm(v, axis=1)
        e = vecdeg(v, u)
        w = 1 / ds**2 / (1 + (e / 0.5) ** 2) ** 2
    return c, int((e < 1).sum()), float(np.median(ds))


def k_pair(a):
    e, Rp, sh = a
    r = pl.RUN
    i, j = e
    ia, ja = usable(r, i), usable(r, j)
    X, Y = r.u(i)[ia], r.u(j)[ja]
    if min(len(X), len(Y)) < 20:
        return e, None
    p, q = r.ray[r.F(i)][ia], r.ray[r.F(j)][ja]
    m = best(X, Y, 0.85, (p, q @ Rp.T, None, min(75 + 3 * sh, 175), 0, 0))
    if len(m) < 20:
        return e, None
    sd = zlib.crc32(f"L{i}-{j}-{r.seed}".encode())
    v = verify(p[m[:, 0]], q[m[:, 1]], sd)
    if v is None or v["in"].sum() < 20:
        return e, None
    return e, dict(
        m=whole(r, i, j, m[v["in"]]),
        R=v["R"],
        t=v["t"],
        n=int(v["in"].sum()),
        sign=v["sign"],
        cells=min(cover(p[m[v["in"], 0]]), cover(q[m[v["in"], 1]])),
        sigt=float(np.degrees(np.sqrt(np.trace(v["cov"][3:, 3:])))),
    )


def plausible(r, e, d, R, C, sp, sh, LM):
    """Returns verdict and numbers. Position needs the scale that the chain landmarks give."""
    i, j = e
    rot = angdeg(d["R"].T @ R[i].T @ R[j])
    tol = 3 * np.degrees(sh[i, j]) + 2
    pred = R[i].T @ (C[j] - C[i])
    step = r.step
    if rot > tol:
        return "rotation", rot, np.nan
    out = []
    for a, b, Rab, m in ((i, j, d["R"], d["m"]), (j, i, d["R"].T, d["m"][:, ::-1])):
        x = LM[r.off[a] + m[:, 0]]
        z = place(dict(R=Rab), None, r.ray[r.F(b)][m[:, 1]], (x - C[a]) @ R[a])
        if z and z[1] >= 10:
            c = z[0] if a == i else -(d["R"] @ z[0])
            out.append((np.linalg.norm(c - pred), z[1]))
    if not out:
        return "no scale", rot, np.nan
    gap = min(out)[0]
    return ("ok" if gap < 3 * sp[i, j] + step else "position"), rot, gap / (3 * sp[i, j] + step)


def pm(e):
    return [round(float(np.median(e)), 2), round(float(e.max()), 2)]


def solve_path(r, edges, R, C):
    from . import smooth
    from .drift import without_drift

    T, _ = tracks(r, edges)
    first = getattr(r, "share", 1.0) == 1.0
    R0, C0 = rotavg(r, edges, priors(r, dirs=False), R), perturb(r, C, r.seed, getattr(r, "share", 1.0))
    if first and r.on.drift_free_start:
        far = {e for e in edges if r.s[e[1]] - r.s[e[0]] >= MINGAP}
        U, X, _ = refine_points(r, tracks(r, [e for e in edges if e not in far])[0], R, C0)
        C0 = without_drift(r, R, C0, R0, sorted(far), landmarks(r, U, X))
    R, C1, *_ = smooth.smooth_solve(r, edges, R0, C0, ((6.0, 0), (1.5, 0), (0.6, 0)), 8)
    if (
        first and r.on.second_solve_percent
    ):  # the same start once more, with a wide first limit and more rounds, if too many return links go against the first solve
        n = sum(r.s[b] - r.s[a] >= MINGAP for a, b in edges)
        bad = len(r.flag)
        again = bad > r.on.second_solve_percent / 100 * n
        if again:
            R, C1, *_ = smooth.smooth_solve(r, edges, R0, C0, ((20.0, 0), (6.0, 0), (1.5, 0), (0.6, 0)), 40)
        r.log.add(
            "   first solve judged",
            against=bad,
            links=int(n),
            share=round(float(bad / max(n, 1)), 4),
            solved_again=bool(again),
            against_after=len(r.flag),
        )
    r.share = 0.1
    return R, C1, T


def gapscale(C, C0):
    return C * np.median(np.linalg.norm(np.diff(C0, axis=0), axis=1)) / np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))


def drift(r, C, near, acc):
    """Chain error at the first loop closures: gap of the chain path at accepted links against the one-step scale of those links, as a share of distance walked."""
    if not acc:
        return {}
    w = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    e = sorted(acc, key=lambda e: e[1])[:20]
    return dict(
        first_loop_seconds=[round(float(r.s[e[0][0]]), 1), round(float(r.s[e[0][1]]), 1)],
        first_loops_chain_gap_share_of_walk=round(float(np.median([np.linalg.norm(C[b] - C[a]) / (w[b] - w[a]) for a, b in e])), 4),
    )


def slipped(r, links):
    """Links between places seen twice whose turn is off from what the links around them say: under a repeating ceiling, or along equal windows, a
    part of the matches slips by one cell. Same test as for the kept-back pairs (score.turned_alone). The path is not asked, so nothing is taken out
    for contradicting it. If more than a fifth are off, none is: so many are not slips. Returns the links to leave out, and how many were off."""
    from .score import LEFT_OUT, turned_alone

    e = sorted(links)
    if not e:
        return set(), 0
    rows = np.zeros((len(e), 7))
    rows[:, 4:7] = logm(np.array([r.E[x]["R"] for x in e]))
    off = turned_alone(r.k[np.array(e)] / 24, rows, r.I)
    n = int(off.sum())
    return {x for x, o in zip(e, off) if o} if n <= LEFT_OUT * len(e) else set(), n


def k_loops(r, near, R, C, T, rounds=3):
    r.step = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))
    acc, tried = set(), {}
    rows = []
    for q in range(rounds):
        sp, sh = uncertainty(r, C, acc)
        b = r.base
        dist = np.linalg.norm(C[b][:, None] - C[b][None], axis=2)
        view = 6 * r.step
        score = dist / (3 * sp[np.ix_(b, b)] + view)
        score[abs(r.s[b][:, None] - r.s[b][None]) < MINGAP] = 9
        o = np.argsort(score, 1)[:, :10]
        cand = {tuple(sorted((int(b[i]), int(b[j])))) for i in range(len(b)) for j in o[i] if score[i, j] < 1}
        npath = len(cand)
        sim = similar(r, 10 if q == 0 else 0)
        cand = allowed(r, cand | sim | set(tried))
        new = [e for e in cand if e not in tried]
        for e, d in pmap(k_pair, [(e, R[e[0]].T @ R[e[1]], np.degrees(sh[e])) for e in new]):
            tried[e] = d
        U, g, _ = refine_points(r, T, R, C)
        LM = landmarks(r, U, g)
        why = {}
        now = set()
        for e in cand:
            d = tried[e]
            if d is None or d["n"] < 40 or d["cells"] < 10:
                why["few matches"] = why.get("few matches", 0) + 1
                continue
            v, rot, gap = plausible(r, e, d, R, C, sp, sh, LM)
            why[v] = why.get(v, 0) + 1
            if v == "ok":
                now.add(e)
                r.E[e] = d
        if r.on.leave_out_slipped_links:
            out, n = slipped(r, now)
            now -= out
            why["turn off from the links around it"] = n
            why["left out for that"] = len(out)
        acc = now
        near_ = drift(r, C, near, acc) if q == 0 else {}
        r.log.add(
            f"6 loops round {q + 1}",
            **near_,
            from_path=npath,
            from_similarity=len(sim),
            tested=len(new),
            accepted=len(acc),
            reasons=why,
            median_sigma_steps=round(float(np.median(sp) / r.step), 2),
        )
        rows.append(len(acc))
        if not acc:
            break
        R, C1, T = solve_path(r, near + sorted(acc), R, C)
        C = gapscale(C1, C)
        r.log.add(f"6 path after round {q + 1}")
        if q and abs(rows[-1] - rows[-2]) < 0.02 * rows[-1] and not new:
            break
    return acc, R, C, T, tried


def refine_points(r, T, R, C):
    X, a, e = triangulate(T, R, C)
    rs = np.degrees(residuals(T, R, C, X))
    k = (rs < 1.5) & (a[T.pt()] > 1)
    U, gp_, _ = T.subset(k, 2)
    return U, X[gp_], None
