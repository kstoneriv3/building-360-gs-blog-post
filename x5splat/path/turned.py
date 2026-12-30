"""Is a path turned over, or a part of it?
Judged on placed photos only: neighbours against the gyro, and calm photos (acceleration within 10% of gravity) against gravity. A path fails if any neighbour pair is over 20 deg off the gyro, or any calm photo over 90 deg off gravity."""

import numpy as np

from .geom import angdeg


def at(s):
    return f"{int(s) // 60}:{s % 60:05.2f}"


def spans(s, bad, gap=5.0):
    q = s[bad]
    c = np.flatnonzero(np.diff(q) > gap)
    a, b = np.r_[q[0], q[c + 1]], np.r_[q[c], q[-1]]
    return ", ".join(at(x) if x == y else f"{at(x)} to {at(y)}" for x, y in zip(a[:5], b[:5])) + (" and more" if len(a) > 5 else "")


def turned(I, k, R, placed=None, pair=20.0, up=90.0):
    """None, or a sentence that names the moments. I: the gyro of the clip, calibrated. k: frame numbers. R: camera to world, z up."""
    g = np.ones(len(k), bool) if placed is None else np.asarray(placed, bool)
    k, R = np.asarray(k)[g], np.asarray(R)[g]
    s = k / 24
    why = []
    if len(k) < 2 or getattr(I, "from_pictures", False):
        return None  # turns from pictures are no judge of a path from pictures: on a hard walk they were wrong where the path was right
    i = np.flatnonzero(np.diff(s) <= 4.01)
    e = np.atleast_1d(angdeg(np.einsum("nji,njk->nik", I.rel(k[i], k[i + 1]), np.einsum("nji,njk->nik", R[i], R[i + 1]))))
    b = np.flatnonzero(e > pair)
    if len(b):
        why.append(
            "neighbour photos off the gyro: "
            + ", ".join(f"{at(s[i[x]])} with {at(s[i[x] + 1])} by {e[x]:.0f} deg" for x in b[:5])
            + (f" and {len(b) - 5} more" if len(b) > 5 else "")
        )
    u, n, _ = I.up(k)
    a = np.degrees(np.arccos(np.clip(np.einsum("nij,nj->ni", R, u)[:, 2], -1, 1)))
    w = (abs(n - 1) < 0.1) & (a > up)
    if w.any():
        why.append(f"{int(w.sum())} calm photos up to {a[w].max():.0f} deg off gravity: {spans(s, w)}")
    return "path turned over; " + "; ".join(why) if why else None
