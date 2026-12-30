"""Turn camera poses into the input of the splat: level world, masks, depth fitted to the path, and first points.

SCENE/scene.npz   photos (names, ticks, poses, held), points of the path (means, sizes, colours). World: z is up, usual one-second step = 0.12.
                  origin, turn, scale lead from the path to this world
                  lens_step (only with two lens centres): from the middle of the camera to the front lens, camera axes, world units
SCENE/masks/      what each photo may teach (white)
SCENE/depth/      distance along each ray in world units, 400x800, 0 = unknown
SCENE/note.json   what was used and what was left out
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from numpy.linalg import norm
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .. import settings
from ..path.workers import Pool
from .lenses import lens_of

STEP = 0.12  # world units per usual one-second step: the size for which the training rates were set
WORST, UNSURE = 0.18, 0.18  # a depth map may miss the path's own points by this share (median); pixels less sure than this are dropped
FAR = 1000  # world units a camera may lie from the middle: 32-bit numbers step by 0.00006 there
SURE_TRACK = 4  # photos that must see a point before it may judge depth
SH0 = 0.28209479177387814
SPREAD, LOGDEPTH = np.radians(8), 0.35  # reach of a correction in direction and in log distance


def level(up):
    """Rotation that turns `up` to +z."""
    axis = np.cross(up, [0, 0, 1])
    s = norm(axis)
    if s < 1e-12:
        return Rotation.from_rotvec([np.pi if up[2] < 0 else 0, 0, 0]).as_matrix()
    return Rotation.from_rotvec(axis * (np.arctan2(s, up[2]) / s)).as_matrix()


def at(b, grid):
    """Value of a panorama grid in the directions b."""
    h, w = grid.shape
    return grid[
        ((np.arcsin(b[:, 1].clip(-1, 1)) / np.pi + 0.5) * h).astype(int).clip(0, h - 1),
        ((np.arctan2(b[:, 0], b[:, 2]) / (2 * np.pi) + 0.5) * w).astype(int) % w,
    ]


def sphere(h, w):
    g = np.mgrid[:h, :w]
    la, lo = ((g[0] + 0.5) / h - 0.5) * np.pi, ((g[1] + 0.5) / w - 0.5) * 2 * np.pi
    return np.stack((np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)), -1)


# ---------------------------------------------------------------- masks
N, THIN, NEAR = 1000, 5.5, 8.0
_y, _x = (np.mgrid[:N, :N] + 0.5) / (N / 2) - 1
_r = np.hypot(_x, _y)
_t = _r * np.radians(86)
_RAY = None


def splat_mask(seam, path_keep, keep, down):
    """People mask of the splat, plus what it misses of the camera stick and its shadow. The path's mask also hides poles and railings, because the
    network takes them for a selfie stick. From it only thin strips below the horizon, close to a masked person or shadow, stay hidden."""
    global _RAY
    _RAY = sphere(800, 1600).astype("f") if _RAY is None else _RAY
    d = down / norm(down)
    e = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
    e /= norm(e)
    b = np.cross(d, e)
    q = np.cos(_t)[..., None] * d + (np.sin(_t) / np.maximum(_r, 1e-6))[..., None] * (
        _x[..., None] * e + _y[..., None] * b
    )  # level map, looking straight down
    u = ((np.arctan2(q[..., 0], q[..., 2]) / (2 * np.pi) + 0.5) * 1600).astype(int) % 1600
    w = ((np.arcsin(q[..., 1].clip(-1, 1)) / np.pi + 0.5) * 800).astype(int).clip(0, 799)
    inside = _r < 1
    only_path = (seam & keep & ~path_keep)[w, u] & inside
    person = cv2.distanceTransform((keep[w, u] | ~inside).astype(np.uint8), 2, 5) * 0.172
    count, lab = cv2.connectedComponents(only_path.astype(np.uint8))
    wide, near, edge = np.zeros(count), np.full(count, 99.0), np.zeros(count, bool)
    np.maximum.at(wide, lab.ravel(), (cv2.distanceTransform(only_path.astype(np.uint8), 2, 5) * 0.172).ravel())
    np.minimum.at(near, lab.ravel(), person.ravel())
    edge[np.unique(lab[only_path & (_r > 0.99)])] = True  # reaches the horizon: a post or a rail, not a shadow
    shut = (wide < THIN) & (near < NEAR) & ~edge
    shut[0] = False
    a = np.arccos((_RAY @ d.astype("f")).clip(-1, 1))
    X, Y = _RAY @ e.astype("f"), _RAY @ b.astype("f")
    s = a / np.radians(86) / np.maximum(np.hypot(X, Y), 1e-6)
    px, py = [((v * s + 1) * N / 2).astype(int).clip(0, N - 1) for v in (X, Y)]
    back = shut[lab[py, px]] & (a < np.radians(86))
    return seam & (path_keep | (keep & ~cv2.dilate(back.astype(np.uint8), np.ones((3, 3))).astype(bool)))


# ---------------------------------------------------------------- depth
def correction(b, x, e, B, X):
    """Weighted mean of the errors e of near points (in direction b and log distance x), pulled to zero where nothing is near. Also the support."""
    d, i = cKDTree(np.hstack((b / SPREAD, (x / LOGDEPTH)[:, None]))).query(
        np.hstack((B / SPREAD, (X / LOGDEPTH)[:, None])), k=min(24, len(x))
    )
    w = np.exp(-0.5 * d**2)
    return (w * e[i].clip(-1.5, 1.5)).sum(1) / (w.sum(1) + 0.18), w.sum(1)


def fit_depth(z, spread, mask, b, r, point, long, bend):
    """Depth in world units, how it was made and its error. Three of four points of the path fit it, the fourth judges it."""
    empty = np.zeros(z.shape, np.float16)
    sure = np.isfinite(z) & (z > 0) & np.isfinite(spread) & (spread < UNSURE) & mask
    d = at(b, z)
    use = (d > 0) & np.isfinite(d) & at(b, mask) & long
    b, x, y, judge = b[use], np.log(d[use]), np.log(r[use]), point[use] % 4 == 0
    if (~judge).sum() >= 16 and judge.sum() >= 8:
        scale = np.exp(np.median((y - x)[~judge]))
        error = float(np.median(abs(scale / np.exp((y - x)[judge]) - 1)))
        if error <= WORST:
            return np.where(sure, z * scale, 0).astype(np.float16), "one scale", error
    if not bend or (~judge).sum() < 40 or judge.sum() < 8:
        return empty, "dropped", np.nan
    g = np.median((y - x)[~judge])
    e = (y - x)[~judge] - g
    a, s = correction(b[~judge], x[~judge], e, b[judge], x[judge])
    t = s > 1
    error = float(np.median(abs(np.exp(x[judge] + g + a - y[judge])[t] - 1))) if t.sum() >= 8 else np.inf
    if error > WORST:
        return empty, "dropped", error
    l = np.log(z[sure])
    a, s = correction(b[~judge], x[~judge], e, sphere(*z.shape)[sure], l)
    out = np.zeros(z.shape, "f")
    out[sure] = np.where(s > 1, np.exp(l + g + a), 0)
    return out.astype(np.float16), "bent", error


def one(i):
    J = JOB
    name, k = J["names"][i], int(J["ticks"][i])
    w, o = J["work"], J["out"]
    read = lambda p: cv2.imread(str(p), 0) > 0
    mask = splat_mask(J["seam"], read(w / "masks" / f"{name}.png"), read(w / "people_splat" / f"{name}.png"), J["down"][k])
    cv2.imwrite(str(o / "masks" / f"{name}.png"), mask.astype(np.uint8) * 255)
    s = slice(J["cut"][i], J["cut"][i + 1])
    b, r, point = J["ray"][s], J["r"][s], J["point"][s]
    im = cv2.imread(str(w / "f4" / name))[..., ::-1]
    colour = np.stack([at(b, im[..., c]) for c in range(3)], 1) if len(b) else np.zeros((0, 3))
    how, error = "held", np.nan
    if not J["held"][i]:
        q = np.load(w / "depth" / f"{name}.npz")
        z, spread = q["radial"].astype("f"), q["uncertainty"].astype("f")
        small = cv2.resize(mask.astype(np.uint8), z.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        z, how, error = fit_depth(z, spread, small, b, r, point, J["long"][s], J["bend"])
        np.savez_compressed(o / "depth" / f"{name}.npz", radial=z)
    return colour, how, error


def run(work, path, out):
    global JOB
    work, path, out = Path(work), Path(path), Path(out)
    on = settings.load(work)
    for d in ("masks", "depth"):
        (out / d).mkdir(parents=True, exist_ok=True)
    m = np.load(path / "model.npz")
    refused = json.loads((work / "refused_masks.json").read_text())
    bad = set(refused["refused"]) | set(refused["missing"])
    whole = m["k"] % 24 == 0
    # A photo without points of the path has a position that nothing in the picture supports. It never reaches the splat.
    use = whole & m["placed"] & ~np.isin(m["k"], list(bad))
    j = np.flatnonzero(use)
    k, R, C, X = m["k"][j], m["R"][j], m["C"][j], m["X"]
    note = {
        "photos": len(j),
        "left out, position without support": [int(q) for q in m["k"][whole & ~m["placed"]]],
        "left out, people mask refused": sorted(int(q) for q in bad),
    }
    if len(j) < 16:
        raise SystemExit(f"Only {len(j)} photos can be used. That is too few for a splat")
    down = np.load(
        path / "down.npy" if (path / "down.npy").exists() else work / "down.npy"
    )  # of a stitched video it is known only after the path
    u = -np.einsum("nij,nj->ni", R, down[k])
    up = np.median(u, 0)
    up /= norm(up)
    note["tilt against the accelerometer, degrees, median and 95%"] = (
        np.percentile(np.degrees(np.arccos((u @ up).clip(-1, 1))), [50, 95]).round(2).tolist()
    )
    Q, near, mid = level(up), np.diff(k) <= 30, np.median(C, 0)
    scale = STEP / np.median(norm(np.diff(C, axis=0), axis=1)[near])
    move = lambda x: scale * (x - mid) @ Q.T
    poses = np.repeat(np.eye(4)[None], len(j), 0)
    poses[:, :3, :3], poses[:, :3, 3] = Q @ R, move(C)
    far = norm(poses[:, :3, 3], axis=1).max()
    if not far < FAR:
        raise SystemExit(
            f"A camera lies {far:.0f} units from the middle of the path, where the usual step is {STEP}. The limit is {FAR}. "
            "Training uses 32-bit numbers, which are too coarse at that distance. The path has probably flown apart"
        )
    X = move(X)
    back = np.full(len(m["k"]), -1)
    back[j] = np.arange(len(j))
    cam, point = back[m["cam"]], np.repeat(np.arange(len(X)), np.diff(m["off"]))
    seen = cam >= 0
    order = np.flatnonzero(seen)[np.argsort(cam[seen], kind="stable")]
    cam, point = cam[order], point[order]
    ray = m["b"][order].astype(float)
    ray /= norm(ray, axis=1, keepdims=True)
    v = np.einsum("nji,nj->ni", poses[cam, :3, :3], X[point] - poses[cam, :3, 3])
    lens = {}
    if "lens_m" in m:  # the path is in metres and was solved with both lenses at their own places: distances count from the lens
        lens["lens_step"] = (0.5 * float(m["lens_m"]) * scale * m["lens_axis"]).astype("f")
        v -= lens_of(ray, lens["lens_step"].astype(float))
    r = norm(v, axis=1)
    miss = np.degrees(2 * np.arcsin((norm(v / r[:, None] - ray, axis=1) / 2).clip(0, 1)))
    note["point error, degrees, median and 90%"] = np.percentile(miss, [50, 90]).round(3).tolist()
    if np.median(miss) > 0.3:
        raise SystemExit("The points of the path do not fit its photos")
    held = np.arange(len(j)) % on.hold_out_every == 0 if on.hold_out_every else np.zeros(len(j), bool)
    length = np.bincount(point, minlength=len(X))
    names = [f"frame_{q:08d}.jpg" for q in k]
    JOB = dict(
        names=names,
        ticks=k,
        work=work,
        out=out,
        seam=cv2.imread(str(work / "seam.png"), 0) > 127,
        down=down,
        ray=ray,
        r=r,
        point=point,
        held=held,
        cut=np.searchsorted(cam, np.arange(len(j) + 1)),
        long=length[point] >= SURE_TRACK,
        bend=on.fitted_depth,
    )
    with Pool() as pool:
        done = pool.map(one, range(len(j)), 4)
    how = np.array([d[1] for d in done])
    errors = np.array([d[2] for d in done])
    note["depth maps"] = {
        "one scale": int((how == "one scale").sum()),
        "bent": int((how == "bent").sum()),
        "dropped": int((how == "dropped").sum()),
        "median error": round(float(np.median(errors[np.isfinite(errors)])), 3) if np.isfinite(errors).any() else None,
    }
    cols = np.zeros((len(X), 3))
    np.add.at(cols, point, np.concatenate([d[0] for d in done]))
    keep = np.bincount(point[~held[cam]], minlength=len(X)) >= 2
    X, cols = X[keep], cols[keep] / length[keep, None]
    extra = path / "extra_points.npz"
    if extra.exists():
        q = np.load(extra)
        X, cols = np.concatenate((X, move(q["xyz"]))), np.concatenate((cols, q["rgb"].astype(float)))
        note["extra points"] = len(q["xyz"])
    gap = np.sqrt((cKDTree(X).query(X, k=4)[0][:, 1:] ** 2).mean(1))
    size = gap.clip(*np.percentile(gap[gap > 0], [1, 99]))
    note.update({"points of the path": len(X), "held for scoring": int(held.sum()), "scale": float(scale)})
    np.savez(
        out / "scene.npz",
        names=np.array(names),
        ticks=k,
        poses=poses.astype("f"),
        held=held,
        means=X.astype("f"),
        sizes=size.astype("f"),
        rgb=cols.astype("f"),
        origin=mid,
        turn=Q,
        scale=scale,
        **lens,
    )  # scene = scale * turn @ (path - origin), in 64 bits
    (out / "note.json").write_text(json.dumps(note, indent=1))
    print(json.dumps(note))
    empty = (how == "dropped").sum() / max(1, (~held).sum())
    if empty > 0.05:
        print(f"WARNING: {100 * empty:.0f}% of the depth maps could not be fitted to the path. Those photos add no start points from depth")


if __name__ == "__main__":
    run(*sys.argv[1:4])
