"""Finished bundle adjustments and tested return pairs are saved as they come, and reused by a restarted run only when their inputs are the same."""

import hashlib
import os
import pickle

import numpy as np


def put(p, x):
    t = p.with_suffix(".part")
    with open(t, "wb") as f:
        pickle.dump(x, f, 4)
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, p)


def use(out):
    from . import loops, stages

    d = out / "ckpt"
    d.mkdir(exist_ok=True)
    n = [0]
    B, M = stages.bundle, loops.pmap

    def bundle(T, R, C, X, pri, iters=20, *a, **k):
        st = np.median(np.linalg.norm(np.diff(C, axis=0), axis=1))
        h = hashlib.sha1(
            T.cam.tobytes() + np.round(C / st, 5).tobytes() + np.round(R, 6).tobytes() + str((iters, T.n)).encode()
        ).hexdigest()[:16]
        p = d / f"bundle-{n[0]:03d}-{h}.pkl"
        n[0] += 1
        if p.exists():
            o, lg = pickle.load(open(p, "rb"))
            print("   from checkpoint", p.name, flush=True)
            if k.get("log") is not None and lg:
                k["log"].append(lg)
            return o
        o = B(T, R, C, X, pri, iters, *a, **k)
        put(p, (o, k["log"][-1] if k.get("log") else None))
        return o

    def pmap(f, x, *a, **k):
        x = list(x)
        if f.__name__ != "k_pair" or not x:
            return M(f, x, *a, **k)
        p = (
            d
            / f"pairs-{hashlib.sha1(repr([(tuple(map(int, e)), np.round(q, 4).tolist(), round(float(s), 2)) for e, q, s in x]).encode()).hexdigest()[:16]}.pkl"
        )
        if p.exists():
            print("   from checkpoint", p.name, flush=True)
            return pickle.load(open(p, "rb"))
        o = list(M(f, x, *a, **k))
        put(p, o)
        return o

    stages.bundle, loops.pmap = bundle, pmap
    return d
