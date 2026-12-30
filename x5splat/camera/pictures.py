"""Read an Insta360 X5 video: panoramas, times and camera values. Nothing has to be typed; everything comes from the file.

WORK/recording.json   file, frame rate, number of ticks, camera values
WORK/f4/              1600x800 panoramas, four per second, in the camera's own fixed frame
WORK/wide/            3840x1920 panoramas, one per second, for the splat
WORK/seam.png         white is usable: lens field without the seam. For a stitched video see path/data.py
WORK/down.npy         direction of gravity in the panorama, for every tick
"""

import hashlib
import json
import multiprocessing as mp
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

from ..clock import QUARTER, TICKS, frame_of_tick, nominal, tick_count
from .gyro import Gyro
from .lens import refine
from .panorama import Panorama
from .reader import Insv
from .video import Video, is_video, resized

# Sensor to panorama axes: right = -gz, down = +gx, forward = -gy. The small tilt that is left is measured for every video.
NOMINAL = {"axes": [[0, 0, -1], [1, 0, 0], [0, -1, 0]], "shift_s": 0.0, "lens": None}
KINDS = {
    "f4": dict(width=1600, over=2, quality=95, every=QUARTER),
    "wide": dict(width=3840, over=1, quality=93, every=TICKS),
    "turns": dict(width=1600, over=2, quality=95, every=1),
}
SECONDS = 60  # the longest piece of work


def frame_times(clip, shift):
    """Time of the middle row at mid-exposure on the gyro clock. The stored stamp marks the end of the exposure of the middle row."""
    rows = [clip.exposure.get(i, (np.nan, np.nan)) for i in range(clip.frames)]
    stamp, shutter = np.array(rows).T
    if np.isnan(stamp).any():
        raise SystemExit(f"{int(np.isnan(stamp).sum())} frames of the video have no exposure time")
    return stamp - shutter / 2 + shift


def gravity(gyro, seconds=4.0):
    """Down direction in the panorama: acceleration averaged in a gyro-steadied frame."""
    steady = np.einsum("nji,nj->ni", gyro.Q, gyro.acc)
    n = max(3, int(seconds / np.median(np.diff(gyro.t))))
    down = -np.einsum("nij,nj->ni", gyro.Q, uniform_filter1d(steady, n, axis=0, mode="nearest"))  # at rest it reads upwards
    return down / np.linalg.norm(down, axis=1, keepdims=True)


def fingerprint(path):
    """Size and hash of the first and last MiB: tells two videos apart in no time."""
    h, size = hashlib.sha256(), path.stat().st_size
    with path.open("rb") as f:
        h.update(f.read(2**20))
        f.seek(max(0, size - 2**20))
        h.update(f.read())
    return f"{size}-{h.hexdigest()[:16]}"


def keep(work, r):
    p = work / "recording.json"
    if p.exists():
        old = json.loads(p.read_text())
        if (old["fingerprint"], old["unit"]) != (r["fingerprint"], r["unit"]):
            raise SystemExit(f"{work} holds another video or other camera values. Use a new output folder")
    work.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=1))


def describe_video(path, work):
    """The same for a stitched 360-degree video: no camera values, no gyro, and down is where the video has it."""
    try:
        clip = Video(path)
    except (ValueError, IndexError, OSError) as e:
        raise SystemExit(f"{path.name} cannot be used: {e}") from None
    r = dict(
        path=str(path),
        video=True,
        fingerprint=fingerprint(path),
        fps=str(clip.fps),
        frames=clip.frames,
        ticks=tick_count(clip.frames, clip.fps),
        unit={},
    )
    if clip.size[0] < 3840:
        r["note"] = f"the video is only {clip.size[0]} wide: the splat will be less sharp than from 3840 or more"
    keep(work, r)
    np.save(work / "down.npy", np.tile([0.0, 1.0, 0.0], (r["ticks"], 1)))
    return r


def lens_axis(rig, change=None):
    """Direction from the back lens to the front one, in the axes of the panorama. The front lens made the half of the panorama on this side."""
    z = [c.r_cam_body[2] for c in (refine(rig, change) if change is not None else rig).lenses]
    return ((z[0] - z[1]) / np.linalg.norm(z[0] - z[1])).tolist()


def describe(path, work, calibration=None):
    """Write recording.json, or check that the work folder belongs to the same video and camera values."""
    path, work = Path(path).resolve(), Path(work)
    if is_video(path):
        return describe_video(path, work)
    unit = {**NOMINAL, **(json.loads(Path(calibration).read_text()) if calibration else {})}
    try:
        clip = Insv(path)
        fps = nominal(clip.fps)
    except (ValueError, KeyError, IndexError, OSError) as e:
        raise SystemExit(f"{path.name} cannot be used: {e}. This version reads original .insv files of the Insta360 X5") from None
    r = dict(
        path=str(path),
        fingerprint=fingerprint(path),
        fps=str(clip.fps),
        frames=clip.frames,
        ticks=tick_count(clip.frames, clip.fps),
        unit=unit,
        lens_axis=lens_axis(clip.rig, unit["lens"]),
    )
    times = frame_times(clip, unit["shift_s"])
    gyro = Gyro(clip.imu, unit["axes"])
    if times[0] < gyro.t[0] + 0.05 or times[-1] > gyro.t[-1] - 0.05:
        raise SystemExit("The gyro does not cover the whole video")
    if fps != TICKS:
        r["note"] = f"{fps} frames per second: this version was tested with 24"
    keep(work, r)
    at = [frame_of_tick(k, clip.fps) for k in range(r["ticks"])]
    np.save(work / "down.npy", gravity(gyro)[np.clip(np.searchsorted(gyro.t, times[at]), 0, len(gyro.t) - 1)])
    return r


@lru_cache(maxsize=4)
def tables(path, lens, width):
    """Sampling tables of one picture size. They take seconds to make, so a process keeps them for its next piece."""
    rig = Insv(path).rig
    return Panorama(rig if lens is None else refine(rig, lens), width)


def piece(a):
    """All picture sizes of one piece of the video, so that it is decoded only once."""
    work, kinds, first, last, threads, *only = a
    work = Path(work)
    cv2.setNumThreads(threads)
    r = json.loads((work / "recording.json").read_text())
    todo = {
        kind: {
            k for k in (only[0] if only else range(first, last, KINDS[kind]["every"])) if not (work / kind / f"frame_{k:08d}.jpg").exists()
        }
        for kind in kinds
    }
    ticks = set().union(*todo.values())
    if not ticks:
        return 0
    if is_video(r["path"]):
        clip = Video(r["path"], threads)
        tick = {frame_of_tick(k, clip.fps): k for k in ticks}
        for i, image in clip.read(sorted(tick)):
            for kind in kinds:
                if tick[i] in todo[kind]:
                    save(
                        work / kind / f"frame_{tick[i]:08d}.jpg",
                        resized(image, KINDS[kind]["width"]),
                        [cv2.IMWRITE_JPEG_QUALITY, KINDS[kind]["quality"]],
                    )
        return sum(map(len, todo.values()))
    clip = Insv(r["path"], threads)
    lens = None if r["unit"]["lens"] is None else tuple(r["unit"]["lens"])
    rates = Gyro(clip.imu, r["unit"]["axes"]).rate(frame_times(clip, r["unit"]["shift_s"]))
    pano = {kind: tables(r["path"], lens, KINDS[kind]["width"] * KINDS[kind]["over"]) for kind in kinds}
    own = {kind: tables(r["path"], lens, KINDS[kind]["width"]) for kind in kinds}
    if first == 0 and "f4" in kinds:
        save(work / "seam.png", own["f4"].seam_keep.astype(np.uint8) * 255)
    tick = {frame_of_tick(k, clip.fps): k for k in ticks}
    for i, images in clip.read(sorted(tick)):
        k = tick[i]
        for kind in kinds:
            if k in todo[kind]:
                s, p = KINDS[kind], pano[kind]
                image = p.render(images, rates[i], own[kind].gains(images))
                if s["over"] > 1:
                    image = cv2.resize(image, (s["width"], s["width"] // 2), interpolation=cv2.INTER_AREA)
                save(work / kind / f"frame_{k:08d}.jpg", image, [cv2.IMWRITE_JPEG_QUALITY, s["quality"]])
    return sum(map(len, todo.values()))


def more(work, ticks):
    """Pictures between the quarter seconds, in WORK/turns, where the camera turns so fast that they are needed."""
    (Path(work) / "turns").mkdir(exist_ok=True)
    ticks = sorted(map(int, ticks))
    jobs = [(str(work), ["turns"], 0, 0, 2, ticks[i : i + 60]) for i in range(0, len(ticks), 60)]
    if jobs:
        with mp.get_context("spawn").Pool(min(3, len(jobs))) as pool:
            pool.map(piece, jobs)


def save(path, image, options=()):
    part = path.with_name(path.stem + ".part" + path.suffix)
    if not cv2.imwrite(str(part), image, list(options)):
        raise OSError(path)
    os.replace(part, path)


def piece_ticks(n, workers):
    """Length of one piece of work: whole seconds, and short enough that a short video also keeps all processes busy."""
    return TICKS * max(1, min(SECONDS, -(-n // (2 * workers * TICKS))))


def run(work, kinds, workers, threads=2):
    work, kinds = Path(work), kinds.split(",")
    for kind in kinds:
        (work / kind).mkdir(exist_ok=True)
    n = json.loads((work / "recording.json").read_text())["ticks"]
    size = piece_ticks(n, workers)
    jobs = [(str(work), kinds, k, min(n, k + size), threads) for k in range(0, n, size)]
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        made = sum(pool.imap_unordered(piece, jobs))
    if "f4" in kinds and not (work / "seam.png").exists():
        save(work / "seam.png", np.full((800, 1600), 255, np.uint8))  # a stitched video; path/data.py draws the edges if asked
    print(f"{made} pictures made")


if __name__ == "__main__":
    import sys

    run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
