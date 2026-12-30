"""The ways to find and describe points in a picture. Each takes a grey 2:1 uint8 picture, a number of points and a mask (zero hides),
and returns positions (n, 2) in pixels and RootSIFT descriptors (n, 128), strongest first."""

import os

import numpy as np

from . import build, view_sift

SPHERE = "sphere_cuda"  # spherical SIFT on the graphics card, gpu/sphere_sift.py. The usual way
SPHERE_CPU = "sphere_cpu"  # the same points, found on the processor. Used where the card cannot run the first
VIEWS = "views_cpu"  # ordinary SIFT of OpenCV in twelve round views, on the processor, view_sift.py


def sphere():
    from .gpu import card

    card.start()
    from .gpu.sphere_sift import SphereSift

    return SphereSift()


def sphere_cpu():
    build.need("g++", "to build spherical SIFT for the processor", "On Ubuntu: sudo apt install g++")
    os.environ.setdefault("SPHERICAL_SIFT_CACHE", str(build.CACHE))
    from .spherical_sift import core, native

    native.library()

    def find(image, budget, mask):
        if image.min() == image.max():
            return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
        found = native.features(image, budget, *core.PRESETS["five"], mask, 1)
        return found.xy, found.descriptors

    return find


def get(name):
    ways = {SPHERE: sphere, SPHERE_CPU: sphere_cpu, VIEWS: lambda: view_sift.extract}
    if name not in ways:
        raise SystemExit(f"There is no descriptor {name}. Known: {', '.join(ways)}")
    return ways[name]()
