"""A better start for the first solve with return links. Along a chain of neighbours the size of the path drifts: after some minutes the same wall can
come out half as large again. A solve that starts there can end in a wrong path. Here the drift is taken out first, in two small linear problems:
one size per photo, then one place per photo. Return links that disagree with the rest count little. The links between neighbours are the sure ones and keep
their weight: false return links between places that look alike can agree with each other, and would tear the chain."""

import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve


def averaged(a, b, y, sigma, n, sure, rounds=30, bound=2.0):
    """x with x[a] - x[b] near y, for n unknowns, and the error of every row in sigmas.
    A row counts less the more it disagrees, except the first `sure` rows; the bound narrows from wide."""
    m = len(a)
    rows = np.arange(m)
    A = coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[rows, rows], np.r_[a, b])), (m, n)).tocsr()
    first = coo_matrix(([1.0], ([0], [0])), (n, n))  # holds x[0] at zero
    w = np.ones(m)
    for k in range(rounds):
        W = diags(w / sigma**2)
        x = spsolve((A.T @ W @ A + 1e-9 * eye(n) + 1e6 * first).tocsc(), A.T @ (W @ y)).reshape(n, -1)
        e = np.linalg.norm(A @ x - y, axis=1) / sigma
        w = 1 / (1 + (e / max(bound, 20 * 0.7**k)) ** 2)
        w[:sure] = 1
    return x, e


def seen_from_both(link, points, turns, places, rays, rng):
    """What one link says: the size of the path at its second photo against its first (logarithm) and how sure that is, the way from the first to the
    second in world axes, once in the size of each, and the usual distance of what they see. None if they share too few points of the path.
    points: the matched points as the path has them near the first and near the second photo. rays: the same matches as directions."""
    from .loops import place

    both = np.isfinite(points[0]).all(1) & np.isfinite(points[1]).all(1)
    if both.sum() < 10:
        return None
    x, y = points[0][both], points[1][both]
    i, j = rng.integers(len(x), size=(2, 400))
    i, j = i[i != j], j[i != j]
    ratio = np.log(np.linalg.norm(y[i] - y[j], axis=1).clip(1e-9) / np.linalg.norm(x[i] - x[j], axis=1).clip(1e-9))
    size = np.median(ratio)
    sigma = max(1.5 * np.median(abs(ratio - size)) / np.sqrt(both.sum() / 4), 0.05)
    there = place(link, None, rays[1], (points[0] - places[0]) @ turns[0][0])
    back = place(dict(R=link["R"].T), None, rays[0], (points[1] - places[1]) @ turns[0][1])
    if not there or not back or min(there[1], back[1]) < 10:
        return None
    return size, sigma, turns[1][0] @ there[0], -(turns[1][1] @ back[0]), there[2]


def without_drift(r, R, C, R_new, returns, points):
    """New places for all photos. R, C: the chain. R_new: the turns to use from now on. returns: the return links. points: per feature, its point in the chain or nan."""
    n = r.n
    a = np.arange(n - 1)
    rng = np.random.default_rng(0)
    use, said = [], []
    for i, j in returns:
        m = r.E[i, j]["m"]
        f, g = r.off[i] + m[:, 0], r.off[j] + m[:, 1]
        s = seen_from_both(r.E[i, j], (points[f], points[g]), ((R[i], R[j]), (R_new[i], R_new[j])), (C[i], C[j]), (r.ray[f], r.ray[g]), rng)
        if s:
            use.append((i, j))
            said.append(s)
    if not use:
        return C
    i, j = np.array(use).T
    size, sigma, there, back, far = (np.array(q) for q in zip(*said))
    matches = np.array([r.E[q, q + 1]["n"] if r.E.get((q, q + 1)) else 1 for q in a])
    loose = np.clip(0.5 / np.sqrt(np.maximum(matches, 1)), 0.015, 0.5)  # how far the size may drift from one photo to the next
    grow, e_size = averaged(np.r_[a + 1, i], np.r_[a, j], np.r_[np.zeros(n - 1), size][:, None], np.r_[loose, sigma], n, n - 1)
    grow = grow[:, 0]
    way = np.einsum("nij,nkj,nk->ni", R_new[:-1], R[:-1], np.diff(C, axis=0)) * np.exp((grow[1:] + grow[:-1]) / 2)[:, None]
    long = np.linalg.norm(way, axis=1)
    step = np.median(long)
    there, back, far = there * np.exp(grow[i])[:, None], back * np.exp(grow[j])[:, None], far * np.exp(grow[i])
    unsure = 0.2 * step + 0.03 * far + np.linalg.norm(there - back, axis=1) / 2
    new, e_place = averaged(
        np.r_[a + 1, j], np.r_[a, i], np.concatenate([way, (there + back) / 2]), np.r_[0.1 * long + 0.02 * step, unsure], n, n - 1
    )
    r.log.add(
        "   drift of the size taken out",
        return_links=len(use),
        largest_against_smallest=round(float(np.exp(np.ptp(grow))), 2),
        links_that_agree_in_size=round(float((e_size[n - 1 :] < 4).mean()), 3),
        links_that_agree_in_place=round(float((e_place[n - 1 :] < 4).mean()), 3),
    )
    return new
