"""Optical flow between neighbouring quarter-second pictures, in both directions. Writes flow4.npy: pairs x 2 x 80 x 160 x 2, int16 in 1/32 pixel of a
640x320 picture, one value per 4x4 pixels. The picture is extended by 48 pixels on each side, because it wraps around."""

import ctypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..build import flow_library

PAD, BLOCK = 48, 256


def small(path):
    return cv2.resize(cv2.imread(str(path), 0), (640, 320), interpolation=cv2.INTER_AREA)


def run(work):
    work = Path(work)
    files = sorted((work / "f4").glob("frame_????????.jpg"))
    ticks = np.array([int(p.stem[6:]) for p in files])
    if len(files) < 2 or (np.diff(ticks) != 6).any():
        raise SystemExit("Some quarter-second pictures are missing")
    cv2.setNumThreads(1)
    lib = flow_library()
    n = len(files) - 1
    out = np.empty((n, 2, 80, 160, 2), np.int16)
    address = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, n, BLOCK):
            a = np.stack(list(pool.map(small, files[s : s + BLOCK + 1])))
            a = np.ascontiguousarray(np.concatenate([a[..., -PAD:], a, a[..., :PAD]], -1))
            u, v, m = a[:-1], a[1:], len(a) - 1
            for d, (p, q) in enumerate(((u, v), (v, u))):
                part = np.empty((m, 80, 160, 2), np.int16)
                if lib.flow_pairs(736, 320, m, address(p), address(q), address(part), 4, PAD, PAD + 640):
                    raise SystemExit("Optical flow failed: " + lib.flow_error().decode())
                out[s : s + m, d] = part
    with open(work / "flow4.part", "wb") as f:
        np.save(f, out)
    os.replace(work / "flow4.part", work / "flow4.npy")
    print("flow", n, "pairs")


if __name__ == "__main__":
    run(sys.argv[1])
