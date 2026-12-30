"""Small pictures of a video, one every few seconds, to judge the scene before a run.

OUT/look-01.jpg ...   12 upright panoramas each, with their time. People are NOT hidden: the pictures are for the owner of the video"""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .camera import pictures
from .camera.panorama import Panorama
from .camera.reader import Insv
from .camera.sfm_io import clock
from .camera.video import Video, resized
from .clock import TICKS, frame_of_tick
from .places import upright

WIDTH, PAGE = 768, 12


def run(recording, out, every=10.0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        r = pictures.describe(recording, Path(t) / "work")
        down = np.load(Path(t) / "work/down.npy")
    video = r.get("video")
    clip = Video(r["path"], 2) if video else Insv(r["path"], 2)
    ticks = list(range(0, r["ticks"], max(1, round(every * TICKS))))
    pano, tiles, names, light = None if video else Panorama(clip.rig, WIDTH), [], [], []
    for k, (_, images) in zip(ticks, clip.read([frame_of_tick(k, clip.fps) for k in ticks])):
        im = resized(images, WIDTH) if video else pano.render(images, None, pano.gains(images))
        x, y = upright(down[k], WIDTH)
        im = cv2.remap(
            im,
            (x * WIDTH - 0.5).astype("f"),
            (y * WIDTH / 2 - 0.5).clip(0, WIDTH / 2 - 1).astype("f"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        light.append(float(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean()))
        for c, w in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(im, clock(k, TICKS), (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, w, cv2.LINE_AA)
        tiles.append(im)
    for n in range(0, len(tiles), PAGE):
        t = tiles[n : n + PAGE]
        t += [np.zeros_like(t[0])] * (len(t) % 2)
        names.append(out / f"look-{n // PAGE + 1:02d}.jpg")
        cv2.imwrite(str(names[-1]), np.vstack([np.hstack(t[i : i + 2]) for i in range(0, len(t), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    says = dict(
        minutes=round(r["ticks"] / TICKS / 60, 1),
        pictures=len(tiles),
        sheets=[p.name for p in names],
        brightness_0_to_255=[round(v) for v in light],
    )
    (out / "look.json").write_text(json.dumps(says, indent=1))
    print(f"{says['minutes']} minutes, {len(tiles)} pictures in {len(names)} sheets: {out}/look-*.jpg")
    print(f"Mean brightness (0 to 255): darkest {min(light):.0f}, middle {np.median(light):.0f}, brightest {max(light):.0f}")
