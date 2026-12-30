"""Choose frames (one per second, plus the quarter-second frames where the gyro turns over 45 deg/s or flow is weak), extract features.
Writes features.npz: frame numbers k, extra flag, offsets, xy (1600 px), desc uint8."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .. import features, settings
from ..camera.pictures import more
from .data import grey, keep_mask
from .flowfit import COL
from .geom import angdeg
from .imu import Imu
from .workers import Pool

WEAK, TURN, FAST = 4.0, 45.0, 200.0


def extract(im, mask):
    if mask is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    xy, d = FIND(im, BUDGET, mask)
    return xy.astype(np.float32), np.clip(np.rint(d * 512), 0, 255).astype(np.uint8)


def job(a):
    cv2.setNumThreads(1)
    return a[1], *extract(*inputs(a))


def inputs(a):
    """Grey picture and mask at its size; two times None where almost everything is hidden."""
    clip, k = a
    global KEEP
    m = keep_mask(clip, k) if k % 24 == 0 else None
    if m is None:
        if "KEEP" not in globals():
            KEEP = np.load(Path(clip) / "carried.npz")["keep"]
        m = KEEP[k // 6]
    if m.mean() < 0.02:
        return None, None
    m = cv2.resize(m.astype(np.uint8) * 255, (1600, 800), interpolation=cv2.INTER_NEAREST)
    return grey(clip, k), m


def on_card(clip, ks, s):
    """Spherical SIFT for all pictures, or None if the card cannot do it. Then all points are made on the processor, so that a walk never has two kinds."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    global FIND, BUDGET
    try:
        FIND, BUDGET = features.get(s.descriptor), s.features_per_picture
        out = []
        cv2.setNumThreads(1)
        inputs((clip, int(ks[0])))
        with ThreadPoolExecutor(4) as T:
            q = deque(T.submit(inputs, (clip, int(k))) for k in ks[:8])
            for i, k in enumerate(ks):
                a = q.popleft().result()
                i + 8 < len(ks) and q.append(T.submit(inputs, (clip, int(ks[i + 8]))))
                out.append((k, *extract(*a)))
        return out
    except (Exception, SystemExit) as e:
        print(
            f"WARNING: spherical SIFT could not run on the graphics card, so the same points are found on the processor (descriptor={features.SPHERE_CPU}), which is slower: {(str(e) or type(e).__name__).strip().splitlines()[0][:300]}",
            flush=True,
        )


def select(clip):
    I = Imu(clip)
    M = np.load(Path(clip) / "motion.npz")["M"]
    n = len(M) + 1
    base = np.arange(0, n * 6 - 5, 24)
    out = set(base.tolist())
    why = [0, 0]
    ds = M[:, COL.index("dirsig")]
    for k in base[:-1]:
        fast = angdeg(I.rel(k, k + 24)) > TURN
        d = ds[k // 6 : k // 6 + 4]
        weak = np.isnan(d).any() or np.nanmax(d) > WEAK
        if fast or weak:
            out |= {k + 6, k + 12, k + 18}
            why[0] += fast
            why[1] += weak
    if I.from_pictures and settings.load(clip).turn_pictures:  # no gyro to bridge a fast turn: a picture every twelfth of a second there
        q = np.flatnonzero(I.unknown | (np.degrees(np.linalg.norm(np.nan_to_num(M[:, :3]), axis=1)) * 4 > FAST)) * 6
        add = np.unique(np.r_[q + 2, q + 4])
        more(clip, add)
        out |= set(np.r_[q, q + 6, add].tolist())
        print(len(q), "quarter seconds of fast turning,", len(add), "pictures added")
    return np.array(sorted(out)), why


def run(clip):
    (Path(clip) / "turns").mkdir(exist_ok=True)
    global FIND, BUDGET
    s = settings.load(clip)
    ks, why = select(clip)
    t = time.time()
    r = on_card(clip, ks, s) if s.descriptor == features.SPHERE else None
    used = features.SPHERE_CPU if s.descriptor == features.SPHERE and r is None else s.descriptor
    if r is None:
        FIND, BUDGET = features.get(used), s.features_per_picture
        with Pool() as P:
            r = P.map(job, [(clip, int(k)) for k in ks], 4)
    n = np.array([len(x[1]) for x in r])
    np.savez(
        Path(clip) / "features.npz",
        k=ks,
        off=np.r_[0, np.cumsum(n)],
        xy=np.concatenate([x[1] for x in r]),
        desc=np.concatenate([x[2] for x in r]),
        descriptor=used,
    )
    print(
        len(ks),
        "frames,",
        (ks % 24 > 0).sum(),
        "extra; seconds with fast turn / weak flow",
        why,
        "; features p5/50/95",
        np.percentile(n, [5, 50, 95]),
        round(time.time() - t),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
