"""The full solve: pictures, gyro, gravity, flow direction and speed, and a prior that the walking speed changes slowly (the batch form of a Kalman smoother)."""

import numpy as np

from . import solver
from .geom import epipolar
from .loops import MINGAP, pm
from .pipeline import D2
from .stages import moved, priors, refine, tracks

# Change of velocity between neighbouring steps, per axis, as a share of the local walking speed per root second. Measured .25, widened by 1.4
ACC = 0.35


def local_speed(r, C):
    v = np.linalg.norm(np.diff(C, axis=0), axis=1) / np.diff(r.s)
    m = np.array([np.median(v[max(0, i - 15) : i + 16]) for i in range(len(v))])
    return np.maximum(m, 0.2 * np.quantile(v, 0.9))  # floor keeps stops possible


def keep_size(p, C, s, t, walk=None):
    """What the motion term may not shrink. The geometric mean of the steps of every s seconds. t: time of every camera. walk: walk of every camera, for joined models."""
    b = p.vel[1]
    g = [] if walk is None else [walk[p.vel[0]]]
    if s:
        g.append(t[b] // s)
        p.geomean = True
    if g:
        p.vel = (*p.vel[:7], np.unique(np.stack(g, 1), axis=0, return_inverse=True)[1].ravel())
    p.S0 = p.size(C)[0]
    return p


def smooth_priors(r, C):
    """Everything priors() holds, plus motion terms. Lengths are relative to the running walking speed of the path given."""
    p = priors(r, dirs=False)
    i = np.arange(r.n - 1)
    q = []
    for a in i:
        e = r.E.get((a, a + 1))
        m = r.flow_motion(a, a + 1, r.on.gyro) if r.on.flow else None
        if e and e["sigt"] < 10:
            q.append((a, e["t"], max(2 * e["sigt"], 0.5)))
        elif m and m["sig"] < 30:
            q.append((a, m["t"], 2 * m["sig"]))
    if q:
        p.dirs = (
            np.array([x[0] for x in q]),
            np.array([x[0] + 1 for x in q]),
            np.array([x[1] for x in q]),
            D2(np.array([x[2] for x in q])),
        )
    z = [(a, m["len"]) for a in i if r.on.flow and (m := r.flow_motion(a, a + 1, r.on.gyro)) and np.isfinite(m["len"])]
    if z:
        p.speed = (
            np.array([a for a, _ in z]),
            np.array([a + 1 for a, _ in z]),
            np.log(np.maximum([l for _, l in z], 1e-4)),
            np.full(len(z), 0.35),
            np.zeros(len(z), int),
        )
    p.huber = {"v", "d", "s"}
    if not r.on.steady_motion:
        return p
    dt = np.diff(r.s)
    v = local_speed(r, C)
    a = i[:-1]
    p.vel = (a, a + 1, a + 2, dt[:-1], dt[1:], np.sqrt(v[:-1] * v[1:]), ACC * np.sqrt((dt[:-1] + dt[1:]) / 2))
    return keep_size(p, C, r.on.size_block_s, r.s)


def smooth_solve(r, edges, R, C, stages=((6.0, 0), (1.5, 0), (0.6, 0), (0.3, 0)), iters=12):
    T, _ = tracks(r, edges)
    C0 = C
    for q in stages:
        R, C, U, X, log = refine(r, T, R, C, smooth_priors(r, C), (q,), iters)
    r.log.add("   smooth solve", moved_from_start_steps_p50_max=pm(moved(C0, C)), **pull(r, edges, R, C))
    return R, C, U, X, log


def pull(r, edges, R, C):
    """Links that disagree with the solved path, and steps that break the motion prior."""
    bad = [e for e in edges if link_error(r, e, R, C) > 0.5]
    far = lambda e: r.s[e[1]] - r.s[e[0]] >= MINGAP
    r.flag = [e for e in bad if far(e)]
    out = dict(neighbour_links_against_path=len(bad) - len(r.flag), return_links_against_path=len(r.flag))
    p = smooth_priors(r, C)
    if p.vel is None:
        return out
    a, b, c, d1, d2, v, sg = p.vel[:7]
    z = np.linalg.norm((C[c] - C[b]) / d2[:, None] - (C[b] - C[a]) / d1[:, None], axis=1) / v / sg
    return dict(
        velocity_changes_over_3_sigma=int((z > 3).sum()),
        worst_velocity_change_sigma=round(float(z.max()), 1),
        at_s=round(float(r.s[b[z.argmax()]]), 1),
        **out,
    )


def link_error(r, e, R, C):
    """Median angle between the matched rays of a link and their shared plane, in the solved path."""
    i, j = e
    m = r.E[e]["m"]
    a, b = r.ray[r.F(i)][m[:, 0]], r.ray[r.F(j)][m[:, 1]]
    return np.degrees(np.median(epipolar(a, b, R[i], R[j], C[i], C[j], solver.LENS)))
