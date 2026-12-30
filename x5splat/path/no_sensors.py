"""A stitched video has no accelerometer and no gyro. Which way is up, and what stays unchecked, in plain words."""

import numpy as np

from .geom import angdeg, unit, vecdeg

LEVEL = 5.0  # degrees: the video's own up changes by less than this along a path that was levelled when the video was made
FLAT = 6.0  # a walk is flat enough to give the vertical if it is this many times wider than high
DOUBT = 3.0  # degrees between the turn seen by the flow and the turn of the path


def vertical(R, C):
    """Up in the axes of the path, how it was found ('video', 'walk' or 'guess'), and how much the video's own up changes in degrees (90%)."""
    v = R @ np.array([0.0, -1.0, 0.0])
    up = unit(np.median(v, 0))
    spread = float(np.percentile(vecdeg(v, up), 90))
    if spread < LEVEL:
        return up, "video", spread
    s, axes = np.linalg.svd(C - np.median(C, 0), full_matrices=False)[1:]
    if s[1] > FLAT * s[2]:
        return axes[2] * (1 if axes[2] @ up > 0 else -1), "walk", spread
    return up, "guess", spread


def moments(seconds):
    if not len(seconds):
        return ""
    g = np.split(seconds, np.flatnonzero(np.diff(seconds) > 2) + 1)
    return ", ".join(f"{int(x[0]) // 60}:{x[0] % 60:04.1f}" for x in g[:8]) + (f" and {len(g) - 8} more" if len(g) > 8 else "")


def report(I, k, R, C):
    """Up, and the sentences for the user. I: turns measured in the pictures. k: frame numbers of the placed pictures."""
    up, how, spread = vertical(R, C)
    say = [
        {
            "video": f"Up is where the video has it. It stays within {spread:.1f} degrees along the walk, so the video was levelled when it was made",
            "walk": f"The video was not levelled: its own up changes by {spread:.0f} degrees. Up was taken from the walk, as if the ground were flat. On a slope the splat stands tilted",
            "guess": f"Up is not known: the video's own up changes by {spread:.0f} degrees, and the walk is not flat or is a straight line. The splat may stand tilted",
        }[how],
        "There is no gyro to compare the turns with. A wrong turn shows only where the walk comes back to a place",
        "The real size is not known",
    ]
    near = np.flatnonzero(np.diff(k) <= 24)
    off = angdeg(np.swapaxes(I.rel(k[near], k[near + 1]), 1, 2) @ np.swapaxes(R[near], 1, 2) @ R[near + 1]) > DOUBT
    q = np.unique(np.r_[np.flatnonzero(I.unknown) / 4, k[near][off & I.sure(k[near], k[near + 1])] / 24])
    if len(q):
        say.append(f"Fast turn, blur or few details: the turn of the camera is uncertain at {moments(q)}. Look at the splat there")
    return up, say
