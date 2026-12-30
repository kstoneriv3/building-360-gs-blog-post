"""One named switch for every technique, in one place. Nothing else in the code decides whether a technique runs.

The values are those of the pipeline as it runs today. They are working values, not a decision about a release.
A run writes the switches it really used to WORK/settings.json; every stage reads them from there.
"""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Path
    descriptor: str = "sphere_cuda"  # how points are found: spherical SIFT on the card, or if that cannot run on the processor (sphere_cpu). views_cpu: ordinary SIFT in twelve views
    features_per_picture: int = 3000
    mask_check: bool = True  # refuse people masks that keep far less than usual
    gyro: bool = True  # gyro guides the matching and holds the rotation between neighbours
    gravity: bool = True  # accelerometer gives the vertical
    flow: bool = True  # optical flow guides the matching and gives a weak step length
    fine_correction: bool = True  # Lucas-Kanade refinement of every match
    split_tracks: bool = True  # cut a track that meets a picture twice, instead of dropping it
    steady_motion: bool = True  # the walking speed changes slowly
    size_block_s: int = 20  # the motion rule may not change the size of a block of this length. 0: one block for the walk
    return_links: bool = True
    sky_free_links: bool = True  # no return link may rest on the sky
    link_guard_percent: float = 2.0  # at most this share of return links may be dropped. 0: no guard
    gyro_check_deg: float = 20.0  # match a pair again with the gyro if it differs by more. 0: off
    drift_free_start: bool = True  # take the drift of the size out of the chain before the first solve with return links
    leave_out_slipped_links: bool = True  # leave out links between places seen twice whose turn the links around them contradict
    second_solve_percent: float = (
        10.0  # solve once more, more patiently, if more than this share of the return links goes against the first solve. 0: off
    )
    gyro_everywhere: bool = (
        True  # the last solves use the gyro also where it was kept back for checking. The check is made and saved before that
    )
    gyro_far_deg: float = (
        3.0  # with gyro_everywhere: a kept-back step further off the gyro starts the solve again, with the gyro everywhere
    )
    lens_distance_mm: float = 32.0  # the two lenses of an .insv camera, in the last solve, the start points and the training. 0: one centre. Off for a stitched video
    turned_check: bool = True  # fail a path that is turned over
    path_seed: int = 0  # 0: start from the chain of neighbours as it is. Any other number disturbs the start at random, to test how firmly a path is held
    stitch_mask_deg: float = 0.0  # only for a stitched video: hide this many degrees on both sides of the stitching edges. 0: off
    turn_pictures: bool = True  # only for a stitched video: a picture every twelfth of a second in fast turns
    # Splat
    one_mask_set: bool = False  # the path uses the people masks of the splat
    fitted_depth: bool = True  # bend depth maps to the points of the path where one scale does not fit
    matched_start_points: bool = True  # start points matched between photos
    colour_per_photo: bool = True  # correct the colour of every photo
    depth_loss: bool = True
    structure_loss: float = 0.0  # share of 1 - SSIM in the training: sharper detail. 0: only the difference of the colours. .2 is usual
    keep_best: bool = (
        True  # hand on the state with the best score on kept-out photos, if the last one is worse. Those photos are not in the final score
    )
    splats: int = 0  # 0: from the memory of the graphics card
    draws_per_photo: int = 65
    least_steps: int = 0  # a short video gets at least this many training steps (four photos each)
    photo_width: int = 3840  # or 1920
    hold_out_every: int = 8  # every n-th photo is kept for scoring
    seed: int = 42  # order of the photos and draws in training

    def check(self):
        if self.photo_width not in (3840, 1920):
            raise SystemExit("photo_width is 3840 or 1920")
        return self


def parse(pairs):
    """Settings from texts such as 'gyro=off' or 'splats=1000000'."""
    kinds, got = {f.name: f.type for f in fields(Settings)}, {}
    for p in pairs:
        name, _, value = p.partition("=")
        if name not in kinds:
            raise SystemExit(f"There is no switch {name}. Switches: {', '.join(kinds)}")
        kind = kinds[name] if isinstance(kinds[name], str) else kinds[name].__name__
        if kind == "bool":
            if value.lower() not in ("on", "off", "true", "false", "1", "0"):
                raise SystemExit(f"{name} is on or off")
            got[name] = value.lower() in ("on", "true", "1")
        else:
            try:
                got[name] = {"int": int, "float": float, "str": str}[kind](value)
            except ValueError:
                raise SystemExit(f"{name} needs a number") from None
    return Settings(**got).check()


def save(work, s):
    (Path(work) / "settings.json").write_text(json.dumps(asdict(s), indent=1))


def load(work):
    p = Path(work) / "settings.json"
    return Settings(**json.loads(p.read_text())) if p.exists() else Settings()
