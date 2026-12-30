"""Small spherical geometry kit. Rays: x right, y down, z forward (as in sphere.py). R maps later-camera rays to earlier-camera rays."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def rays(xy, w):  # pixel centres, OpenCV convention
    lon = (xy[..., 0] + 0.5) * 2 * np.pi / w - np.pi
    lat = (xy[..., 1] + 0.5) * 2 * np.pi / w - np.pi / 2
    return np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], -1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def skew(v):
    z = np.zeros(v.shape[:-1])
    x, y, w = np.moveaxis(v, -1, 0)
    return np.stack([np.stack([z, -w, y], -1), np.stack([w, z, -x], -1), np.stack([-y, x, z], -1)], -2)


def expm(v):
    return Rot.from_rotvec(v).as_matrix()


def logm(R):
    return Rot.from_matrix(R).as_rotvec()


def angdeg(R):
    return np.degrees(np.linalg.norm(logm(R), axis=-1))


def vecdeg(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1)))


def epifit(p, q, R0, t0=None, w0=None, rot_sigma=None, scale=np.radians(0.08), iters=12, floor=np.radians(0.02)):
    """Robust epipolar fit t.(p x R q)=0, normalised so residuals are angles (radians).
    rot_sigma: soft prior (rad) holding R near R0. Returns R, t (centre of later camera seen from earlier, signed by
    positive depth), 6x6-ish covariance over (rotation, direction), residuals, weights."""
    w0 = np.ones(len(p)) if w0 is None else w0
    R = R0.copy()

    def nrm(R):
        return np.cross(p, q @ R.T)

    if t0 is None:
        n = nrm(R)
        ln = np.linalg.norm(n, axis=1)
        t0 = np.linalg.eigh((n * w0[:, None] / (ln[:, None] + 0.01)).T @ n)[1][:, 0]
    t = unit(t0)
    s = scale
    for it in range(iters):
        rq = q @ R.T
        n = np.cross(p, rq)
        # angular residual (Sampson-like on the sphere)
        a, b = np.cross(t, p), np.cross(t, rq)
        den = np.sqrt((a**2).sum(1) + (b**2).sum(1)) + 1e-6
        r = (n @ t) / den
        if it:
            s = np.clip(1.5 * np.median(abs(r)[w0 > 0]), floor, scale * (6 if it < 4 else 1.5))
        w = w0 / (1 + (r / s) ** 2) ** 2
        Jr = np.cross(rq, np.cross(t, p)) / den[:, None]  # d r / d omega, R <- exp(omega) R
        B = np.linalg.svd(t[None])[2][1:]  # tangent basis of t
        J = np.concatenate([Jr, n @ B.T / den[:, None]], 1)
        H = (J * w[:, None]).T @ J
        g = J.T @ (w * r)
        if rot_sigma is not None:
            P = (s**2) / rot_sigma**2
            H[:3, :3] += P * np.eye(3)
            g[:3] += P * logm(R @ R0.T)
        d = -np.linalg.solve(H + 1e-9 * np.eye(5) * np.trace(H), g)
        m = np.linalg.norm(d)
        d *= min(1, 0.2 / max(m, 1e-12))
        R = expm(d[:3]) @ R
        t = unit(t + d[3:] @ B)
    # sign by depth: p*z1 = t + R q*z2, z1 and z2 positive
    rq = q @ R.T
    n = np.cross(p, rq)
    n2 = (n * n).sum(1)
    z1 = (np.cross(t, rq) * n).sum(1)
    z2 = (np.cross(t, p) * n).sum(1)
    good = w > 0.25 * w0
    vote = ((np.sign(z1) + np.sign(z2)) * (w * np.sqrt(n2)))[good].sum()
    if vote < 0:
        t = -t
    frac = abs(vote) / max(2 * (w * np.sqrt(n2))[good].sum(), 1e-12)
    C = np.linalg.inv(H + 1e-12 * np.eye(5)) * s**2
    return dict(R=R, t=t, cov=C, B=B, r=r, w=w, scale=s, sign=float(frac), n=int(good.sum()))


def ranges(p, q, R, t):
    """Midpoint-free ranges z1 (from earlier), z2 with unit baseline t; nan where parallax < tiny or behind."""
    rq = q @ R.T
    n = np.cross(p, rq)
    n2 = (n * n).sum(1)
    z1 = (np.cross(t, rq) * n).sum(1) / np.maximum(n2, 1e-12)
    z2 = (np.cross(t, p) * n).sum(1) / np.maximum(n2, 1e-12)
    bad = (n2 < np.radians(0.15) ** 2) | (z1 <= 0) | (z2 <= 0)
    return np.where(bad, np.nan, z1), np.where(bad, np.nan, z2)


def epipolar(p, q, Ri, Rj, Ci, Cj, lens=None):
    """Angle (rad) between matched rays and their shared plane. lens: see lenses.py; every match then has its own baseline."""
    a, b = p @ Ri.T, q @ Rj.T
    t = np.broadcast_to(Cj - Ci, a.shape)
    if lens is not None:
        t = t + lens(q) @ Rj.T - lens(p) @ Ri.T
    t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    n = np.cross(a, b)
    d = np.sqrt((np.cross(t, a) ** 2).sum(1) + (np.cross(t, b) ** 2).sum(1)) + 1e-6
    return abs((n * t).sum(1)) / d
