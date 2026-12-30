"""Rotation of the camera from pictures alone, on 80 quarter-second intervals. Later stages compare the gyro and its clock with it. Writes sync_rot.npz."""

import sys
from pathlib import Path

import cv2
import numpy as np

from ..camera.spheretrack import Faces, rotation, track
from .data import recording
from .geom import angdeg, epifit
from .imu import Imu


def run(clip):
    if recording(clip).get("video"):
        np.savez(Path(clip) / "sync_rot.npz", k=np.zeros(0, int), R=np.zeros((0, 3, 3)))
        return print("no gyro in this file")
    cv2.setNumThreads(2)
    F = Path(clip) / "f4"
    I = Imu(clip)
    last = max(int(p.stem[6:]) for p in F.glob("frame_????????.jpg"))
    K = np.arange(0, last - 12, 6)
    turn = angdeg(I.rel(K, K + 6))
    rng = np.random.default_rng(0)
    pick = []  # spread over time, half in fast turns
    for b in np.array_split(K, 40):
        z = turn[b // 6]
        pick += [b[np.argsort(z)[int(0.9 * len(z))]], rng.choice(b)]
    fc = Faces(480)
    rows = []
    pq = []
    for k in sorted(set(pick)):
        A, B = [cv2.imread(str(F / f"frame_{i:08d}.jpg"), 0) for i in (k, k + 6)]
        p, q = track(fc, fc.sample(A), fc.sample(B), per_face=250, win=21, back=0.5)
        if len(p) < 80:
            continue
        R, _ = rotation(q, p)
        f = epifit(p, q, R, iters=20)  # no gyro anywhere here
        rows.append((k, len(p), f["scale"], f["n"]))
        pq.append(f["R"])
    k = np.array([r[0] for r in rows])
    V = np.array(pq)
    np.savez(Path(clip) / "sync_rot.npz", k=k, R=V, info=np.array(rows))

    def err(I, ks=k):
        return angdeg(np.swapaxes(I.rel(ks, ks + 6), -1, -2) @ V)

    e = err(I)
    print(len(k), "intervals; image turn deg median/p90", np.percentile(angdeg(V), [50, 90]).round(2))
    print("gyro against pictures, degrees median/p90", np.percentile(e, [50, 90]).round(3))


if __name__ == "__main__":
    run(sys.argv[1])
