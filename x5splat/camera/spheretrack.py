"""Shared measuring tools: cube faces, rotation fits and sub-pixel tracking on the sphere."""

import cv2
import numpy as np

from ..sphere import pixels


def face_rays(size, fov=94.0):
    """Six overlapping views, (6, size, size, 3) unit rays in the panorama frame."""
    f = 0.5 * size / np.tan(np.deg2rad(fov / 2))
    y, x = np.mgrid[:size, :size].astype(float)
    d = np.stack([(x + 0.5 - size / 2) / f, (y + 0.5 - size / 2) / f, np.ones_like(x)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    out, Rs = [], []
    for a in range(4):
        Rs.append(cv2.Rodrigues(np.array([0, a * np.pi / 2, 0]))[0])
    Rs += [cv2.Rodrigues(np.array([s * np.pi / 2, 0, 0.0]))[0] for s in (1, -1)]
    for R in Rs:
        out.append(d @ R.T)
    return np.stack(out), np.stack(Rs), f


class Faces:
    def __init__(self, size=720, fov=94.0):
        self.size = size
        self.d, self.R, self.f = face_rays(size, fov)

    def sample(self, erp, R=None):
        """Faces of a panorama. R maps this frame's rays to the panorama's rays."""
        d = self.d if R is None else self.d @ np.asarray(R).T
        w = erp.shape[1]
        pad = cv2.copyMakeBorder(erp, 2, 2, 2, 2, cv2.BORDER_WRAP)
        pad[:2], pad[-2:] = pad[2], pad[-3]
        out = []
        for k in range(6):
            uv = pixels(d[k], w) + 2
            out.append(cv2.remap(pad, uv, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
        return out

    def bearing(self, k, xy):
        xy = np.asarray(xy, float)
        v = np.column_stack([(xy + 0.5 - self.size / 2) / self.f, np.ones(len(xy))])
        return v / np.linalg.norm(v, axis=1, keepdims=True) @ self.R[k].T


def gray(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im


def sift(faces, images, n=700):
    ex = cv2.SIFT_create(nfeatures=n, contrastThreshold=0.02)
    b, d = [], []
    for k, im in enumerate(images):
        kp, desc = ex.detectAndCompute(gray(im), None)
        if kp:
            b.append(faces.bearing(k, [p.pt for p in kp]))
            d.append(np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-6)))
    return np.concatenate(b), np.concatenate(d)


def matches(a, b, ratio=0.8):
    m = cv2.BFMatcher(cv2.NORM_L2)
    back = {q.trainIdx: q.queryIdx for q in m.match(b[1], a[1])}
    ij = [
        (p.queryIdx, p.trainIdx)
        for p, q in m.knnMatch(a[1], b[1], k=2)
        if p.distance < ratio * q.distance and back.get(p.queryIdx) == p.trainIdx
    ]
    i, j = np.array(ij).T
    return a[0][i], b[0][j]


def wahba(a, b, w=None):
    """R with b ~ R a."""
    u, _, vt = np.linalg.svd((b if w is None else b * w[:, None]).T @ a)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


def angle(a, b):
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) / 2, 0, 1)))


def rotation(a, b, start_deg=1.0, rng=0):
    """Robust b ~ R a: two-point RANSAC, then reweighting. Returns R and errors in degrees."""
    r = np.random.default_rng(rng)
    ij = r.integers(len(a), size=(600, 2))
    best, score = None, -1
    for i, j in ij:
        if abs(a[i] @ a[j]) > 0.98:
            continue
        R = wahba(a[[i, j]], b[[i, j]])
        s = (angle(a @ R.T, b) < start_deg).sum()
        if s > score:
            best, score = R, s
    return refine(a, b, best)


def refine(a, b, R, steps=12):
    for _ in range(steps):
        e = angle(a @ R.T, b)
        s = max(np.median(e[e < 2]) * 1.5, 1e-3) if (e < 2).any() else 1.0
        R = wahba(a, b, 1 / (1 + (e / s) ** 2) ** 2)
    return R, angle(a @ R.T, b)


def track(faces, A, B, per_face=500, win=15, back=0.15, masks=None):
    """Corners of A followed into B on every face. Returns bearings in both."""
    out = []
    for k, (p, q) in enumerate(zip(A, B, strict=True)):
        p, q = gray(p), gray(q)
        # Stay inside the 90 degree core so views do not repeat points.
        m = np.zeros_like(p)
        edge = int(self_margin(faces))
        m[edge:-edge, edge:-edge] = 255
        if masks is not None:
            m &= masks[k]
        c = cv2.goodFeaturesToTrack(p, per_face, 0.01, 7, mask=m)
        if c is None:
            continue
        opt = dict(winSize=(win, win), maxLevel=3, criteria=(3, 40, 0.003))
        n, s1, _ = cv2.calcOpticalFlowPyrLK(p, q, c, None, **opt)
        r, s2, _ = cv2.calcOpticalFlowPyrLK(q, p, n, None, **opt)
        c, n, r = (z.reshape(-1, 2) for z in (c, n, r))
        ok = (s1.ravel() > 0) & (s2.ravel() > 0) & (np.linalg.norm(c - r, axis=1) < back)
        ok &= ((n > 2) & (n < faces.size - 3)).all(1)
        out.append(np.hstack([faces.bearing(k, c[ok]), faces.bearing(k, n[ok])]))
    z = np.concatenate(out) if out else np.empty((0, 6))
    return z[:, :3], z[:, 3:]


def self_margin(faces):
    return max(1, (faces.size - 2 * faces.f) / 2)
