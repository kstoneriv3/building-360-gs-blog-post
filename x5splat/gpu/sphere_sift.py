"""Spherical SIFT on the card, for panoramas of 1600 x 800: points of five sizes, from 2 to 5 pixels. Where two sizes find one spot, one point is kept.

It needs about 3 GiB on the card. The tables are computed at the start, in a few seconds."""

import numpy as np

from .. import build
from ..spherical_sift import core, cuda

HEIGHT = 800


class SphereSift:
    def __init__(self):
        self.extractor = cuda.Extractor(HEIGHT, library=build.load_cuda(build.HERE / "spherical_sift/cuda.cu", "--fmad=false"))

    def __call__(self, image, budget, mask):
        """image: grey, uint8. mask: zero hides. Positions (n, 2) in pixels and RootSIFT descriptors (n, 128), strongest first."""
        if image.min() == image.max():
            return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
        found = self.extractor(image[None], budget, *core.PRESETS["five"], [mask])[0]
        return found.xy, found.descriptors
