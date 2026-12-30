"""Offline return search, for holding back and for recall only: every 2nd second against every 2nd second, >= 15 s apart.
First 1,000 strongest features, then full features where >= 12 matches pass a strict ratio of 0.65 (on 2,408 random pairs of one museum walk this kept all returns with >= 60 matches and 98% of those with >= 40). No gyro, no path. Writes returns.npz with held episodes."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .geom import logm, rays
from .matchlib import best, cover, verify
from .workers import Pool, single


def load(clip):
    z = np.load(Path(clip) / "features.npz")
    return {k: z[k] for k in z.files}


def init(clip):
    single()
    global Z, U
    Z = load(clip)
    U = lambda i, n=None: (lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6))(
        Z["desc"][Z["off"][i] : Z["off"][i + 1]][:n].astype(np.float32)
    )


def row(a):
    i, js = a
    X = U(i, 1000)
    out = []
    full = None
    for j in js:
        if len(best(X, U(j, 1000), 0.65)) < 12:
            continue
        full = U(i) if full is None else full
        m = best(full, U(j))
        p, q = (rays(Z["xy"][Z["off"][s] :][t], 1600) for s, t in ((i, m[:, 0]), (j, m[:, 1])))
        v = verify(p, q, seed=i * 10007 + j)
        if v and v["in"].sum() >= 40:
            out.append((i, j, v["in"].sum(), cover(p[v["in"]]), *logm(v["R"]), *v["t"], v["sign"]))
    return out


def draw(s, label, share, least, seed):
    """Which pairs are kept back. s: the two seconds of each pair, label: its episode. Whole pieces are drawn in random order while they stay
    within `share` of all pairs together: one large piece must not take away the links that the path hangs on. Long episodes are cut
    into pieces of 20 seconds of the first visit, and into shorter ones if less than `least` of the pairs would be kept back."""
    for seconds in (20, 10, 5):
        piece = np.unique(np.stack([label, s[:, 0] // seconds], 1), axis=0, return_inverse=True)[1].ravel()
        sizes, chosen, total = np.bincount(piece), np.zeros(piece.max() + 1, bool), 0
        for one in np.random.default_rng(seed).permutation(len(sizes)):
            if total + sizes[one] <= share * len(s):
                chosen[one] = True
                total += sizes[one]
        if total >= least * len(s):
            break
    return chosen[piece], piece


def held(clip, share=0.2, least=0.1, seed=20261222):
    """The return pairs (in seconds), their rows, which are kept back, and their piece of an episode. Pairs are one episode if both ends are within 4 s."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    z = np.load(Path(clip) / "returns.npz")
    r = z["pairs"]
    k = z["k"] / 24
    s = np.stack([k[r[:, 0].astype(int)], k[r[:, 1].astype(int)]], 1)
    if not len(s):
        return s, r, np.zeros(0, bool), np.zeros(0, int)
    e = cKDTree(s).query_pairs(4.01, p=np.inf, output_type="ndarray")
    label = connected_components(coo_matrix((np.ones(len(e)), e.T), (len(s),) * 2), False)[1]
    back, piece = draw(s, label, share, least, seed)
    place = Path(clip) / "weak_place.json"
    if place.exists():  # a second solve that asks about one place: every pair that starts or ends around it is kept back too
        back = back | near_place(s, *json.loads(place.read_text())["seconds"]).any(0)
    return s, r, back, piece


def near_place(s, a, b, reach=10):
    """Two rows: which pairs start or end within `reach` seconds before second a, and which within `reach` seconds after second b."""
    return np.stack([((s >= a - reach) & (s <= a)).any(1), ((s >= b) & (s <= b + reach)).any(1)])


def banned(clip):
    """Function(sec_i, sec_j) -> True if within 2 s of both ends of a held pair."""
    from scipy.spatial import cKDTree

    s, r, h, _ = held(clip)
    t = cKDTree(s[h]) if h.any() else None
    return lambda a, b: (
        np.zeros(len(a), bool)
        if t is None
        else np.isfinite(t.query(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), distance_upper_bound=2.01, p=np.inf)[0])
    )


def run(clip):
    t = time.time()
    k = np.load(Path(clip) / "features.npz")["k"]
    b = np.flatnonzero(k % 48 == 0)
    jobs = [(i, b[k[b] >= k[i] + 360]) for i in b if (k[b] >= k[i] + 360).any()]
    with Pool(init=init, args=(clip,)) as P_:
        r = [x for y in P_.imap_unordered(row, jobs[::2] + jobs[1::2], 1) for x in y]
    r = np.array(sorted(r)).reshape(-1, 11)
    np.savez(Path(clip) / "returns.npz", pairs=r, k=k)
    s, r, h, e = held(clip)
    print(
        "return pairs tested",
        sum(len(j[1]) for j in jobs),
        "verified >=40:",
        len(r),
        ">=60:",
        (r[:, 2] >= 60).sum(),
        "episodes",
        len(set(e)),
        "held pairs",
        h.sum(),
        "held episodes",
        len(set(e[h])),
        round(time.time() - t),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
