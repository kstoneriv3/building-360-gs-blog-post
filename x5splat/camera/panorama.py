"""Unstabilised panoramas from the two raw X5 lens pictures.

The panorama is in the camera body's fixed frame (see insv_lens). Sampling is
computed once. With a gyro rate, each frame adds a linear update that moves
every row's ray to the frame's reference time (rolling shutter correction).
"""

import ctypes

import cv2
import numpy as np

from ..build import load
from ..sphere import rays

GRID = 8  # sampling is smooth, so it is stored on a coarse grid
TILE = 160  # pixels; only tiles that a lens owns are taken from it


def pointer(x, offset=0):
    return ctypes.c_void_p(x.ctypes.data + offset * x.itemsize)


class Panorama:
    def __init__(self, rig, width, distance=None, feather_deg=1.0, seam_deg=3.0, max_angle=96.0):
        """distance: metres at which both lenses agree exactly. None means infinity.
        feather_deg: half width of the blend. seam_deg: half width of the seam mask."""
        if width % (2 * GRID):
            raise ValueError(f"Width must be a multiple of {2 * GRID}")
        self.rig, self.width, self.distance = rig, width, distance
        h = width // 2
        # Coarse grid nodes at output pixel coordinates, one cell of margin on each side.
        gx = np.arange(-GRID, width + 2 * GRID, GRID, dtype=float)
        gy = np.arange(-GRID, h + 2 * GRID, GRID, dtype=float)
        lon = (gx + 0.5) * 2 * np.pi / width - np.pi
        lat = (gy + 0.5) * np.pi / h - np.pi / 2
        lon, lat = np.meshgrid(lon, lat)
        self.d = np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)], -1)
        self.body_centre = sum(c.centre for c in rig.lenses) / 2
        self.maps, self.rates = [], []
        for c in rig.lenses:
            uv, _ = c.project(self.shift(self.d, c))
            # d(uv)/d(omega) at time offset tau(v): the point seen at tau lies at
            # R(tau)^T d in the body frame then, with R(tau) ~ I + [omega tau]x.
            tau = (np.clip(uv[..., 1], 0, c.size - 1) / (c.size - 1) - 0.5) * rig.readout_s
            step, g = 1e-4, []
            for k in range(3):
                e = np.zeros(3)
                e[k] = step
                moved = np.cross(self.d, e)  # -(e x d)
                g.append((c.project(self.shift(self.d + moved, c))[0] - c.project(self.shift(self.d - moved, c))[0]) / (2 * step))
            self.maps.append(uv.astype(np.float32))
            self.rates.append((np.stack(g, -1) * tau[..., None, None]).astype(np.float32))
        # Which lens owns a pixel: nearer optical axis, decided by the plane between the axes.
        y, x = np.mgrid[:h, :width]
        full = rays(np.stack([x.ravel(), y.ravel()], 1), width).reshape(h, width, 3).astype(np.float32)
        z = [c.r_cam_body[2] for c in rig.lenses]
        normal = (z[0] - z[1]) / np.linalg.norm(z[0] - z[1])
        self.seam_angle = np.degrees(np.arcsin(np.clip(full @ normal, -1, 1))).astype(np.float32)
        w = np.clip(self.seam_angle / (2 * feather_deg) + 0.5, 0, 1) if feather_deg else (self.seam_angle > 0)
        self.weight0 = np.asarray(w, np.float32)[..., None]
        owner = self.seam_angle <= 0
        # Fixed validity: the owning lens must image the ray well inside its field.
        valid = np.zeros((h, width), bool)
        for i, c in enumerate(rig.lenses):
            uv, angle = c.project(self.shift(full, c))
            inside = (angle < max_angle) & (uv > 2).all(-1) & (uv < c.size - 3).all(-1)
            valid |= (owner == i) & inside
        self.seam_keep = valid & (np.abs(self.seam_angle) >= seam_deg)
        # Overlap samples for matching the two lenses' brightness.
        rng = np.random.default_rng(0)
        band = np.flatnonzero(np.abs(self.seam_angle.ravel()) < 3)
        pick = full.reshape(-1, 3)[rng.choice(band, 40000, replace=len(band) < 40000)].reshape(200, 200, 3)
        x = np.clip(np.abs(self.seam_angle) / 60, 0, 1)
        self.fade = np.float32(0.5) * (1 - x * x * (3 - 2 * x))  # each half of the brightness correction fades out away from the seam
        self.kernel = load("panorama")
        # Tiles with the lenses that are seen in them.
        self.tiles = []
        for y in range(0, h, TILE):
            for x in range(0, width, TILE):
                w = self.weight0[y : y + TILE, x : x + TILE]
                self.tiles.append((x, y, w.shape[1], w.shape[0], bool((w > 0).any()), bool((w < 1).any())))
        self.overlap = [c.project(self.shift(pick, c))[0].astype(np.float32) for c in rig.lenses]

    def shift(self, d, lens):
        """Directions from the body centre to directions from one lens."""
        if self.distance is None:
            return d
        return d - ((lens.centre - self.body_centre) / self.distance).astype(d.dtype)

    def gains(self, images):
        """Per-channel log gain of lens 1 over lens 0 in the overlap, in display values."""
        a, b = (
            cv2.remap(cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (uv + 0.5) * 0.25 - 0.5, None, cv2.INTER_LINEAR)
            .reshape(-1, 3)
            .astype(np.float32)
            for im, uv in zip(images, self.overlap, strict=True)
        )
        ok = (np.minimum(a, b) > 12).all(1) & (np.maximum(a, b) < 240).all(1)
        if ok.sum() < 500:
            return np.zeros(3)
        return np.median(np.log(b[ok] / a[ok]), axis=0)

    def render(self, images, omega=None, log_gain=None):
        """omega: body-frame rate in rad/s at the reference time. log_gain: from gains()."""
        maps = [
            base if omega is None else base + rate @ np.asarray(omega, np.float32) for base, rate in zip(self.maps, self.rates, strict=True)
        ]
        scale, k = images[0].shape[0] * 2 / self.width, 1.0  # source px per output px, roughly
        if scale > 1.35:
            # Prefilter before shrinking, otherwise fine texture aliases.
            s = 1.35 / scale
            images = [cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for image in images]
            k = images[0].shape[0] / self.rig.lenses[0].size
        gain = None if log_gain is None else np.asarray(log_gain, np.float32)
        out = np.empty((self.width // 2, self.width, 3), np.uint8)
        work = np.empty(4 * TILE, np.float32)
        for x, y, w, h, *seen in self.tiles:
            parts, factors, keep = (ctypes.c_void_p * 2)(), (ctypes.c_void_p * 2)(), []
            for n in range(2):
                if seen[n]:
                    m = np.empty((h, w, 2), np.float32)
                    self.kernel.tile_map(pointer(maps[n]), maps[n].shape[1], GRID, x, y, w, h, pointer(m), pointer(work))
                    if k != 1.0:
                        m = (m + 0.5) * k - 0.5
                    keep.append(cv2.remap(images[n], m, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
                    parts[n] = keep[-1].ctypes.data
                    if gain is not None:
                        keep.append(np.exp((-1 if n else 1) * self.fade[y : y + h, x : x + w, None] * gain))
                        factors[n] = keep[-1].ctypes.data
            at = y * self.width + x
            self.kernel.tile_blend(parts, factors, pointer(self.weight0, at), self.width, w, h, pointer(out, at * 3))
        return out
