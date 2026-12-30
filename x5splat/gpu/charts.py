"""Six wide square views of a panorama and back. Axes are camera right, down and forward."""

import cv2
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def axes():
    out = []
    for z in ([0, 0, 1], [1, 0, 0], [0, 0, -1], [-1, 0, 0], [0, -1, 0], [0, 1, 0]):
        y = [0, 1, 0] if not z[1] else [0, 0, -z[1]]
        out.append(np.stack([np.cross(y, z), y, z], axis=-1))
    return np.array(out, dtype="f")


def rays(width):
    v, u = np.indices((width // 2, width), dtype="f")
    lon = (u + 0.5 - width / 2) * (2 * np.pi / width)
    lat = (v + 0.5 - width / 4) * (2 * np.pi / width)
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], axis=-1)


class Charts:
    def __init__(self, width=800, n=512, fov=104, source_width=1600):
        self.source_width, self.n, self.width = source_width, n, width
        r = rays(width)
        y, x = np.indices((n, n), dtype="f")
        f = n * 0.5 / np.tan(np.deg2rad(fov / 2))
        self.face = unit(np.stack([x + 0.5 - n / 2, y + 0.5 - n / 2, np.full_like(x, f)], axis=-1))
        self.to_face, self.to_erp, weights = [], [], []
        for rot in np.eye(3, dtype="f") @ axes():
            a = self.face @ rot.T
            u = np.arctan2(a[..., 0], a[..., 2]) * width / (2 * np.pi) + width / 2 - 0.5
            v = np.arcsin(a[..., 1].clip(-1, 1)) * width / (2 * np.pi) + width / 4 - 0.5
            u = (u + 0.5) * (source_width / width) - 0.5
            v = (v + 0.5) * (source_width / width) - 0.5
            self.to_face.append(cv2.convertMaps(u, v.clip(0, source_width // 2 - 1), cv2.CV_16SC2))
            a = r @ rot
            uv = (a[..., :2] / np.maximum(a[..., 2:], 0.1)) * np.float32(f)
            edge = n / 2 - np.abs(uv).max(axis=-1)
            w = (edge / (0.11 * n)).clip(0, 1) ** 2 * np.maximum(a[..., 2], 0) ** 2
            keep = np.flatnonzero(w.ravel() > 0)
            uv = uv.reshape(-1, 2)[keep] + n / 2 - 0.5
            uv = np.pad(uv, ((0, -len(keep) % 512), (0, 0))).reshape(-1, 512, 2)  # OpenCV limits a map to 32766 columns
            weights.append(w)
            self.to_erp.append((keep, cv2.convertMaps(uv[..., 0], uv[..., 1], cv2.CV_16SC2)))
        self.weights = np.array(weights)
        self.weights /= self.weights.sum(axis=0)

    def project(self, image):
        return np.stack([cv2.remap(image, *uv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for uv in self.to_face])

    def scatter(self, images):
        out = np.zeros(self.weights.shape, dtype=images.dtype)
        flat = out.reshape(6, -1)
        for i, (image, (keep, uv)) in enumerate(zip(images, self.to_erp, strict=True)):
            patch = cv2.remap(image, *uv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            flat[i, keep] = patch.reshape(-1)[: len(keep)]
        return out


def split(shape):
    y, x = np.indices(shape)
    return (x // 32 + y // 32) % 2 == 0


def face_offsets(log_range, weights, use):
    """One log factor per view, so that views agree where they overlap."""
    rows, target, ident = [], [], np.eye(6)
    for i in range(6):
        for j in range(i):
            shared = (weights[i] > 0.08) & (weights[j] > 0.08) & use
            if shared.sum() < 32:
                continue
            diff = (log_range[j] - log_range[i])[shared]
            gain = np.sqrt(shared.sum()) / (0.05 + np.median(abs(diff - np.median(diff))))
            rows.append((ident[i] - ident[j]) * gain)
            target.append(np.median(diff) * gain)
    if not rows:
        return np.zeros(6)
    return np.linalg.lstsq(rows, target, rcond=None)[0].clip(-0.7, 0.7)


def blend(c, z, mask):
    """Distance along each ray of the panorama, and how much the views disagree (log)."""
    valid = c.scatter(mask.astype("f")) > 0.99
    fields = c.scatter(np.log(np.maximum(z / c.face[..., 2], 1e-5)))
    weights = c.weights * valid
    weights /= np.maximum(weights.sum(axis=0), 1e-9)
    fields = fields + face_offsets(fields, weights, split(fields.shape[1:]))[:, None, None].astype("f")
    mean = (weights * fields).sum(axis=0)
    return np.where(weights.sum(axis=0) > 0, np.exp(mean), 0), np.sqrt((weights * (fields - mean) ** 2).sum(axis=0))
