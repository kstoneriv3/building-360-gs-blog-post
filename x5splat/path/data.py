"""Readers shared by all path stages. A clip is its work folder."""

import json
from pathlib import Path

import cv2
import numpy as np

from .. import settings
from ..camera.video import seam_keep

REFUSED = {}


def recording(clip):
    return json.loads((Path(clip) / "recording.json").read_text())


def refused(clip):
    if clip not in REFUSED:
        p = Path(clip) / "refused_masks.json"
        REFUSED[clip] = set(json.loads(p.read_text())["refused"]) if p.exists() else set()
    return REFUSED[clip]


def keep_mask(clip, k, size=None):
    """Mask of a one-per-second picture: True keeps. None if there is none or if the mask check refused it."""
    if k in refused(clip):
        return None
    p = Path(clip) / "masks" / f"frame_{k:08d}.jpg.png"
    m = cv2.imread(str(p), 0) if p.exists() else None
    if m is None:
        return None
    return (cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) if size else m) > 0


def picture(clip, k):
    return str(Path(clip) / ("turns" if k % 6 else "f4") / f"frame_{k:08d}.jpg")


def grey(clip, k):
    return cv2.imread(picture(clip, k), 0)


def depth(clip, k):
    """Distance along each ray as the network gives it, 400x800, never scaled with a camera model, and its uncertainty."""
    p = Path(clip) / "depth" / f"frame_{k:08d}.jpg.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["radial"].astype(np.float32), z["uncertainty"].astype(np.float32)


def ticks(clip):
    return sorted(int(p.stem[6:]) for p in (Path(clip) / "f4").glob("frame_????????.jpg"))


def depth_status(clip):
    """(depth maps present, one-per-second pictures that should have one)."""
    ks = [k for k in ticks(clip) if k % 24 == 0]
    return sum((Path(clip) / "depth" / f"frame_{k:08d}.jpg.npz").exists() for k in ks), len(ks)


def require_depth(clip):
    have, want = depth_status(clip)
    if have < want:
        raise SystemExit(f"depth incomplete, {have} of {want} maps")


def person_masks(clip, source="people"):
    """People mask and seam mask, combined (white = keep)."""
    c = Path(clip)
    (c / "masks").mkdir(exist_ok=True)
    if recording(clip).get("video"):
        cv2.imwrite(str(c / "seam.png"), seam_keep(settings.load(clip).stitch_mask_deg).astype(np.uint8) * 255)
    b = cv2.imread(str(c / "seam.png"), 0) > 127
    s = []
    for f in sorted((c / source).glob("*.png")):
        a = cv2.imread(str(f), 0)
        if a is None or a.shape != b.shape:
            raise SystemExit(f"people mask missing or wrong size: {f.name}")
        k = (a > 0) & b
        cv2.imwrite(str(c / "masks" / f.name), k.astype(np.uint8) * 255)
        s.append(k.mean())
    print("masks combined", len(s), "kept share p5/50/95", np.percentile(s, [5, 50, 95]).round(3))
