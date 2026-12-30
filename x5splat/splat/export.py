"""The finished splat as an ordinary PLY file with a sky picture, its score, and pictures to look at.

OUT/splat.ply     z is up; opens in the usual viewers. Colours are those of an average photo
OUT/sky.png       panorama of the sky in the world axes of the PLY: x forward in the middle, z up
OUT/place.json    how the splat is placed relative to the camera poses: splat = scale * turn @ (path - origin), in 64-bit numbers
OUT/look/         photo, splat, and the splat from a place beside or above the photo, side by side. Nothing stands in between, as far as the splat shows
OUT/score.json"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import settings
from ..gpu import card
from . import lenses
from .appearance import Appearance, average, basis, parts, picture
from .render import draw
from .train import choosing, photo, score


def flat(im, yaw, pose, w=960, h=600, fov=75):
    """An ordinary level view of a panorama."""
    y = np.radians(yaw)
    f, r = np.array([np.cos(y), np.sin(y), 0]), np.array([np.sin(y), -np.cos(y), 0])
    M, k = np.stack((r, np.cross(f, r), f), 1), w / 2 / np.tan(np.radians(fov) / 2)
    a, b = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    d = np.stack((a / k, b / k, np.ones_like(a)), -1) @ M.T @ pose[:3, :3]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    W = im.shape[1]
    u, v = (np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5) * W - 0.5, (np.arcsin(d[..., 1].clip(-1, 1)) / np.pi + 0.5) * W / 2 - 0.5
    return cv2.remap(im, u.astype("f"), v.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def aside(distance, pose, yaw, step):
    """A camera place away from the photo with nothing in between: right, left (seen along yaw) or up, whichever has the most room.
    distance: panorama of the distances around the photo, infinite for the sky. Goes at most one step (the way walked in a second), and at most half way to
    the first thing that is within .4 of a step of the line (less in a narrow place). Returns the shift in world axes, its name and its length in steps."""
    h, w = distance.shape
    lo, la = (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, (np.arange(h) + 0.5) / h * np.pi - np.pi / 2
    ray = np.stack((np.cos(la)[:, None] * np.sin(lo), np.repeat(np.sin(la)[:, None], w, 1), np.cos(la)[:, None] * np.cos(lo)), -1)
    y, best = np.radians(yaw), (np.zeros(3), "none", 0.0)
    far = np.where(np.isfinite(distance), distance, 1e6)
    clear = min(0.4 * step, 0.8 * float(np.quantile(far, 0.01)))
    for name, d in (("right", (np.sin(y), -np.cos(y), 0)), ("left", (-np.sin(y), np.cos(y), 0)), ("up", (0, 0, 1))):
        c = ray @ (pose[:3, :3].T @ np.array(d))
        ahead = (far * c)[(c > 0) & (far * np.sqrt((1 - c * c).clip(0)) < clear)]
        s = min(1.0, 0.5 * float(ahead.min()) / step) if len(ahead) else 1.0
        if s > best[2] + 0.05:
            best = s * step * np.array(d), name, s
    return best


def write_ply(path, y):
    g, n = y.cpu().numpy(), len(y)
    X = np.zeros((n, 62), "<f4")
    X[:, :3], X[:, 6:9] = g[:, :3], g[:, 11:14]
    X[:, 9:54] = g[:, 14:].reshape(-1, 15, 3).transpose(0, 2, 1).reshape(-1, 45)
    X[:, 54], X[:, 55:58] = g[:, 10], g[:, 7:10]
    X[:, 58:62] = g[:, 3:7] / np.linalg.norm(g[:, 3:7], axis=1, keepdims=True)
    if not np.isfinite(X).all():
        raise SystemExit("FAIL: the splat contains values that are not numbers")
    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    part = path.with_suffix(".part")
    with part.open("wb") as o:
        o.write(
            (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
                + "".join(f"property float {k}\n" for k in names)
                + "end_header\n"
            ).encode()
        )
        X.tofile(o)
    os.replace(part, path)


@torch.no_grad()
def run(scene, work, train_folder, out):
    card.start()
    scene, work, out = Path(scene), Path(work), Path(out)
    (out / "look").mkdir(parents=True, exist_ok=True)
    z, on = np.load(scene / "scene.npz"), settings.load(work)
    names, held = z["names"].tolist(), np.flatnonzero(z["held"])
    q = torch.load(Path(train_folder) / "final.pt", map_location="cuda", weights_only=True)
    app = Appearance(len(names)).cuda()
    app.load_state_dict(q["app"])
    train = np.flatnonzero(~z["held"]).tolist()
    y, sky = average(q["x"], app, train)
    r = dict(splats=len(y), steps=q["step"], minutes=round(q["minutes"], 1))
    del q["x"]
    write_ply(out / "splat.ply", y)
    (out / "place.json").write_text(
        json.dumps({"rule": "splat = scale * turn @ (path - origin)", **{n: z[n].tolist() for n in ("origin", "turn", "scale")}}, indent=1)
    )
    H = 1024
    la, lo = (0.5 - (np.arange(H) + 0.5) / H) * np.pi, ((np.arange(2 * H) + 0.5) / (2 * H) - 0.5) * 2 * np.pi
    d = np.stack((np.cos(la)[:, None] * np.cos(lo), np.cos(la)[:, None] * np.sin(lo), np.repeat(np.sin(la)[:, None], 2 * H, 1)), -1)
    u8 = lambda t: (t * 255).round().byte().cpu().numpy()[..., ::-1].copy()
    cv2.imwrite(str(out / "sky.png"), u8((basis(torch.from_numpy(d).float().cuda()) @ sky).sigmoid()))
    poses, p = torch.from_numpy(z["poses"]).cuda(), parts(y)
    lens = lenses.of_scene(z)
    pair = None if lens is None else lenses.Pair(lens)  # beside a photo: the same view as the photo. Free views have one place
    r["centres_per_photo"] = 2 if pair else 1
    if on.keep_best:
        held = choosing(held)[1]  # the others chose the best state
    if len(held):
        some = held[np.unique(np.linspace(0, len(held) - 1, min(80, len(held))).astype(int))]
        s = score(None, None, None, some, poses, names, scene, work, on.photo_width, (p, sky, app), pair)
        r.update(
            photos_scored=len(some),
            psnr=round(float(s[:, 0].mean()), 2),
            psnr_best_brightness=round(float(s[:, 1].mean()), 2),
            worst=[[names[some[k]], round(float(s[k, 1]), 2)] for k in s[:, 1].argsort()[:5]],
        )
    C, r["views"] = z["poses"][:, :3, 3], []
    step = float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    look = held if len(held) else np.arange(len(names))
    for n, i in enumerate(look[np.unique(np.linspace(0, len(look) - 1, min(6, len(look))).astype(int))]):
        P, up = z["poses"][i], poses[i].clone()
        yaw = float(np.degrees(np.arctan2(P[1, 2], P[0, 2])))
        c, al, _ = draw(p, poses[i][None], 960)
        d = torch.where(al[0, ..., 0] > 0.5, c[0, ..., 3] / al[0, ..., 0].clamp_min(0.5), torch.inf).cpu().numpy()
        shift, side, far = aside(d, P, yaw, step)
        up[:3, 3] += torch.from_numpy(shift).to(up)
        r["views"].append([names[i], side, round(far, 2)])  # photo, direction, steps
        ref, _ = photo(work / "wide" / names[i], scene / "masks" / f"{names[i]}.png", 3840)
        three = [u8(ref), u8(picture(p, sky, app, poses[i], 3840, pair)[0]), u8(picture(p, sky, app, up, 3840)[0])]
        cv2.imwrite(
            str(out / "look" / f"{n}.jpg"),
            np.concatenate([np.concatenate([flat(v, yaw + t, P) for v in three], 1) for t in (0, 90)]),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
    (out / "score.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


if __name__ == "__main__":
    run(*sys.argv[1:5])
