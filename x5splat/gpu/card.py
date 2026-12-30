"""The graphics card: how much memory a job may use, and how many splats fit."""

import ctypes
import os

GIB = 2**30
OUTSIDE = 0.7  # GiB that the driver and CUDA itself take per process, which PyTorch does not count


def quiet():
    """Let the processor sleep while it waits for the card. Must run before the first CUDA call."""
    try:
        c = ctypes.CDLL("libcuda.so.1")
        d = ctypes.c_int()
        if c.cuInit(0) == 0 and c.cuDeviceGet(ctypes.byref(d), 0) == 0:
            c.cuDevicePrimaryCtxSetFlags_v2(d, 4)
    except OSError:
        pass


def memory():
    """GiB this program may use: the card's memory, or X5SPLAT_GPU_GIB if that is less."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA card was found")
    whole = torch.cuda.get_device_properties(0).total_memory / GIB
    return min(whole, float(os.environ.get("X5SPLAT_GPU_GIB", whole)))


def start():
    """Prepare the card for this process and keep to the limit, counted as the driver counts it."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    quiet()
    import torch

    have = memory()
    whole = torch.cuda.get_device_properties(0).total_memory / GIB
    if have < whole:
        torch.cuda.set_per_process_memory_fraction((have - OUTSIDE) / whole)
    return have


def splats_for(gib, photos):
    """Splat limit. Small cards: 1 million. Larger: 1,250 per photo within what the memory allows."""
    if gib < 14:
        return 1_000_000
    if gib < 22:
        return int(min(3e6, max(1e6, 1250 * photos)) // 1e5 * 1e5)
    return int(min(6e6, max(3e6, 1250 * photos)) // 1e5 * 1e5)
