"""A stitched 360-degree video (equirectangular, for example an MP4 export). It has no gyro, no accelerometer and no exposure times."""

from pathlib import Path

import av
import cv2
import numpy as np

from ..clock import nominal
from .reader import read_frames

SLOWEST = 8  # frames per second: quarter-second steps need different pictures


def is_video(path):
    return Path(path).suffix.lower() != ".insv"


class Video:
    def __init__(self, path, threads=1):
        self.path, self.threads = Path(path), threads
        with av.open(str(self.path)) as c:
            if not c.streams.video:
                raise ValueError("it holds no video")
            v = c.streams.video[0]
            self.size = v.codec_context.width, v.codec_context.height
            self.fps, self.frames = v.average_rate, v.frames
            if not self.fps or self.fps < SLOWEST:
                raise ValueError(f"at least {SLOWEST} frames per second are needed")
            if not self.frames:
                self.frames = int((v.duration * v.time_base if v.duration else c.duration / av.time_base) * self.fps)
        w, h = self.size
        if w != 2 * h:
            raise ValueError(f"the picture is {w} x {h}. A 360-degree video is exactly twice as wide as high (equirectangular)")
        self.clock = nominal(self.fps)

    def read(self, indices):
        """Yield (frame number, picture)."""
        for i, (image,) in read_frames(self.path, indices, [0], self.fps, self.threads, tagged=True):
            yield i, image


def resized(image, width):
    small = image.shape[1] > width
    return (
        image
        if image.shape[1] == width
        else cv2.resize(image, (width, width // 2), interpolation=cv2.INTER_AREA if small else cv2.INTER_CUBIC)
    )


def seam_keep(half_width, width=1600):
    """White except two bands where the lenses of a camera that looks forward meet: 90 degrees to the left and to the right."""
    x = (np.arange(width) + 0.5) / width * 2 * np.pi - np.pi
    y = (np.arange(width // 2) + 0.5) / (width // 2) * np.pi - np.pi / 2
    forward = np.cos(y)[:, None] * np.cos(x)[None]
    return np.abs(np.degrees(np.arcsin(forward))) > half_width
