"""The two lenses of the camera sit 32 mm apart. Which lens saw a ray, and where that lens is, in panorama axes seen from the middle between them."""

from pathlib import Path

import numpy as np

from .data import recording


def axis(clip):
    """Direction from the back lens to the front one. The front lens saw every ray on this side."""
    a = recording(clip).get("lens_axis")
    if a is None:
        raise SystemExit(
            "The directions of the two lenses are not known. Start the run again with the .insv file, or switch lens_distance_mm=0"
        )
    return np.array(a, float)


def beside(axis, metres):
    """Function: rays (n, 3) to the place of the lens behind each ray."""
    return lambda v: np.where(np.asarray(v) @ axis > 0, 0.5 * metres, -0.5 * metres)[:, None] * axis


def offsets(clip, metres):
    return beside(axis(clip), metres)


def of_model(clip, folder):
    """The same for a finished path, or None if it was solved with one centre."""
    z = np.load(Path(folder) / "model.npz")
    return beside(z["lens_axis"], float(z["lens_m"])) if "lens_m" in z.files else None
