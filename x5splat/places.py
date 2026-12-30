"""Shows a person where a path is broken: the time, what is wrong in plain words, photos of the place with people hidden, and how sound the rest is.

It only explains. The verdict is made in path/score.py and nothing here can change it.
OUT/places/   one picture per broken place. Photos of the video: they stay on this computer"""

import shutil
from pathlib import Path

import cv2
import numpy as np

from .camera.sfm_io import clock

SECOND = 24  # ticks
AROUND = 2  # photos, one per second, shown on each side
MOST = 6  # places with pictures
WIDTH = 800  # of one photo in the strip
MARGIN = 24  # pixels of a 1600 wide photo hidden around a person: masks are often a little too small
PRIVATE = "These photos come from your video. People are painted grey, but a mask can miss somebody, and homes stay visible. Look at them before you share this page."


def kind(jump, matches, survived):
    """What is wrong, in plain words."""
    said = []
    if jump:
        said.append(f"The path leaps here: {jump:g} times the usual step between two photos.")
    if matches and survived < 0.5 * matches:
        said.append(
            f"Neighbouring photos show the same details ({matches} matches), but only {survived} of them fit the path. It does not hold the photos before and after firmly together."
        )
    return " ".join(said) or "The path does not hold together here."


def rest(path):
    """How sound the path is as a whole."""
    h, said = path.get("held_returns") or {}, []
    if h.get("pairs", 0) >= 10:
        said.append(
            f"{100 * h['good']:.0f}% of {h['pairs']} picture pairs that were kept back for this test fit the path (at least 90% needed)."
        )
    else:
        said.append("The walk hardly returns to places seen before, so the rest of the path could not be tested in this way.")
    if "placed_1hz" in path:
        said.append(f"{100 * path['placed_1hz']:.1f}% of the photos, one per second, were placed.")
    said.append("This describes the walk as a whole. It does not prove that the parts before and after a broken place fit together.")
    return " ".join(said)


def upright(down, w=WIDTH):
    """Sampling map (x, y) as shares of the panorama that turns it level. down: gravity in the axes of the panorama (x right, y down, z forward)."""
    y = down / np.linalg.norm(down)
    ahead = np.array([0.0, 0, 1]) if abs(y[2]) < 0.9 else np.array([0.0, -1, 0])
    z = ahead - y * (ahead @ y)
    z /= np.linalg.norm(z)
    lon, lat = ((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi, ((np.arange(w // 2) + 0.5) / (w // 2) - 0.5) * np.pi
    d = np.stack(
        (np.cos(lat)[:, None] * np.sin(lon), np.repeat(np.sin(lat)[:, None], w, 1), np.cos(lat)[:, None] * np.cos(lon)), -1
    ) @ np.stack((np.cross(y, z), y, z))
    return np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5, np.arcsin(d[..., 1].clip(-1, 1)) / np.pi + 0.5


def photo(work, tick, down):
    """The level photo of a whole second with people painted grey, or None if there is no photo or no mask."""
    name = f"frame_{tick:08d}.jpg"
    im = cv2.imread(str(work / ("turns" if tick % 6 else "f4") / name))
    masks = [cv2.imread(str(work / d / f"{name}.png"), 0) for d in ("people", "people_splat")]
    if im is None or any(m is None for m in masks):
        return None
    h, w = im.shape[:2]
    hide = np.zeros((h, w), np.uint8)
    for m in masks:  # white: keep
        hide |= (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) < 128).astype(np.uint8)
    r = round(MARGIN * w / 1600)
    hide = np.pad(hide, ((0, 0), (2 * r, 2 * r)), "wrap")
    hide = cv2.dilate(hide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[:, 2 * r : -2 * r]
    im[hide > 0] = 128
    x, y = upright(down)
    return cv2.remap(im, (x * w - 0.5).astype("f"), (y * h - 0.5).clip(0, h - 1).astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def strip(work, first, last, down):
    """Photos around a place, in order of time. Those on both sides of the break have an orange frame."""
    a, b = first // SECOND, -(-last // SECOND)
    tiles = []
    for s in range(max(0, a - AROUND), b + AROUND + 1):
        if s * SECOND >= len(down):
            break
        im = photo(work, s * SECOND, down[s * SECOND])
        if im is None:
            im = np.full((WIDTH // 2, WIDTH, 3), 200, np.uint8)
            cv2.putText(im, "no photo, or no people mask", (60, WIDTH // 4), cv2.FONT_HERSHEY_SIMPLEX, 1, (60, 60, 60), 2, cv2.LINE_AA)
        if a <= s <= b:
            cv2.rectangle(im, (0, 0), (WIDTH - 1, WIDTH // 2 - 1), (0, 140, 255), 14)
        for colour, thick in (((0, 0, 0), 7), ((255, 255, 255), 2)):
            cv2.putText(im, clock(s * SECOND, SECOND), (24, 54), cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, thick, cv2.LINE_AA)
        tiles.append(im)
    tiles += [np.full_like(tiles[0], 255)] * (len(tiles) % 2)
    return np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)])


def explain(out, path):
    """path: the content of path/score.json. Returns what the result page says about broken places, or None if there are none."""
    cv2.setNumThreads(1)  # its threads would block worker processes that are forked later
    out = Path(out)
    shutil.rmtree(out / "places", ignore_errors=True)
    broken = path.get("breaks") or []
    if not broken:
        return None
    ticks, found = path.get("break_ticks") or [], []
    down = np.load(next(p for p in (out / "path/down.npy", out / "work/down.npy") if p.exists())) if ticks else None
    for n, (time, jump, matches, survived) in enumerate(broken):
        row = dict(time=time, what=kind(jump, matches, survived), picture=None)
        if n < min(MOST, len(ticks)):
            (out / "places").mkdir(exist_ok=True)
            row["picture"] = f"places/{n + 1:02d}.jpg"
            cv2.imwrite(str(out / row["picture"]), strip(out / "work", *ticks[n], down), [cv2.IMWRITE_JPEG_QUALITY, 88])
        found.append(row)
    return dict(places=found, rest=rest(path), private=PRIVATE)
