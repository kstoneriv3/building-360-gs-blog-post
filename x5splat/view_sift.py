"""Points from ordinary SIFT (OpenCV) in twelve views of a panorama. The default until spherical SIFT replaced it; kept for comparison (descriptor=views_cpu).

A panorama stretches everything near its top and bottom, so SIFT describes the same object differently when it is seen higher or lower.
Here the sphere is covered by twelve overlapping round views (the corners of an icosahedron). Each view is a stereographic picture, which keeps
all angles: a small patch may change size a little, but never its shape. SIFT runs in each view, and a point is kept only by the view
whose centre is nearest, so nothing is found twice. Needs only NumPy and OpenCV."""

from functools import lru_cache
from itertools import product

import cv2
import numpy as np

from .sphere import pixels

HALF_VIEW = 42  # degrees from the centre of a view to its edge. The farthest point from any centre is 37.4 degrees away


def centers():
    """The twelve corners of an icosahedron."""
    phi = (1 + np.sqrt(5)) / 2
    v = np.array([np.roll([0, i, j * phi], k) for k in range(3) for i, j in product([-1, 1], repeat=2)])
    return v / np.linalg.norm(v[0])


def from_view(uv):
    """Stereographic view coordinates (1 at the centre is one radian) to unit vectors with the view centre along z."""
    u, v = np.moveaxis(uv, -1, 0)
    q = 0.25 * (u * u + v * v)
    return np.stack([u, v, 1 - q], axis=-1) / (1 + q)[..., None]


@lru_cache(maxsize=1)
def views(width):
    """For each view: its axes, centre pixel, scale and the lookup that draws it from the panorama."""
    scale = width / (2 * np.pi)
    side = 2 * round(scale * 2 * np.tan(np.deg2rad(HALF_VIEW / 2)))
    center = (side - 1) / 2
    y, x = np.indices((side, side), np.float32)
    plane = from_view(np.stack([(x - center) / scale, (y - center) / scale], axis=-1))
    result = []
    for z in centers():
        right = np.cross([0, 1, 0], z)
        right /= np.linalg.norm(right)
        basis = np.array([right, np.cross(z, right), z], np.float32)
        lookup = pixels(plane @ basis, width)
        result.append((basis, center, scale, cv2.convertMaps(lookup[..., 0], lookup[..., 1], cv2.CV_16SC2)))
    return result


def extract(image, budget=3000, mask=None, contrast=0.006):
    """Positions (n, 2) and RootSIFT descriptors (n, 128), strongest first. mask: same size as the picture, zero hides."""
    h, w = image.shape
    if w != 2 * h or image.dtype != np.uint8 or budget < 1:
        raise ValueError("Expected a 2:1 grey picture of type uint8 and a positive budget")
    # precise_upscale removes a shift of a quarter pixel in OpenCV's default.
    sift = cv2.SIFT.create(contrastThreshold=contrast, enable_precise_upscale=True)
    axes = centers()
    points, descriptors, scores = [], [], []
    for i, (basis, center, scale, maps) in enumerate(views(w)):
        view = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        keys, d = sift.detectAndCompute(view, None)
        if not keys:
            continue
        v = from_view((np.array([k.pt for k in keys], np.float32) - center) / scale) @ basis
        keep = np.argmax(v @ axes.T, axis=1) == i
        xy = pixels(v, w)
        if mask is not None:
            x, y = np.floor(xy + 0.5).astype(int).T
            keep &= mask[y, x % w] != 0
        points.append(xy[keep])
        descriptors.append(d[keep])
        scores.append(np.array([k.response for k in keys])[keep])
    if not points:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    order = np.argsort(-np.concatenate(scores), kind="stable")[:budget]
    d = np.concatenate(descriptors)[order]
    return np.concatenate(points)[order], np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1))
