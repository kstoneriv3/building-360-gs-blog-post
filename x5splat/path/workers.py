"""Worker processes for the CPU stages."""

import multiprocessing as mp
import os

WORKERS = int(os.environ.get("X5SPLAT_WORKERS", max(1, min(8, (os.cpu_count() or 2) // 2))))
_limit = None


def single():
    """One BLAS and OpenCV thread per worker process."""
    import signal

    import cv2
    from threadpoolctl import threadpool_limits

    global _limit
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    cv2.setNumThreads(1)
    _limit = threadpool_limits(1)


def Pool(n=None, init=None, args=()):
    return mp.get_context("fork").Pool(n or WORKERS, init or single, args)
