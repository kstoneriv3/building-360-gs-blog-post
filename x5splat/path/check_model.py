"""Check a spherical SfM model for breaks along each walk. Writes sfm_check.json into the model folder.

Average error and frame counts cannot show a break, because matches across it are discarded. These checks look for it:
- jump: the camera covers over 6 times the usual distance for that part of the walk, per video frame.
- lost seam: strong matches exist across a cut in the walk, but almost none became shared 3D points.
A jump or lost seam that disappears when up to three cameras in a row are ignored comes from stray cameras: a warning, not a break.
Status is fail (a break, two walks whose matches mostly died, or under 80% of frames), warn, or pass.
"""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..camera.sfm_io import clock, frame_of, read_views, verified_pairs, walk_of

JUMP = 6  # times the local median step
STRONG = 30  # verified matches that make a pair strong
REACH = 3  # neighbours up to this many frames apart
DEAD = 0.05  # share of a strong pair's matches that became one 3D point
WINDOW = 15  # frames on each side for the local median step
LOWEST_COVERAGE, FULL_COVERAGE = 0.8, 0.95
REPORT = "sfm_check.json"


def model_digest(model):
    return sha256((Path(model) / "images.bin").read_bytes()).hexdigest()


def survival(views, pairs):
    """Matches and surviving matches (both features on one 3D point) of each strong pair of registered images."""
    rows = []
    for a, b, matches in pairs:
        if a in views and b in views:
            p, q = views[a].points[matches[:, 0]], views[b].points[matches[:, 1]]
            rows.append((a, b, len(matches), int(((p >= 0) & (p == q)).sum())))
    return rows


def local_steps(centers, frames):
    """Distance per video frame between consecutive cameras, and its local median."""
    speed = np.linalg.norm(np.diff(centers, axis=0), axis=1) / np.diff(frames)
    usual = np.array([np.median(speed[max(0, i - WINDOW) : i + WINDOW + 1]) for i in range(len(speed))])
    # After a long stop, a brisk but normal step (90th percentile) must not count as a jump.
    floor = max(0.2 * np.quantile(speed, 0.9), 1e-12)
    return speed, np.maximum(usual, floor)


def find_jumps(centers, frames):
    """Cuts with a jump, split into real breaks and stray cameras. Cut i lies between cameras i and i + 1."""
    speed, usual = local_steps(centers, frames)
    cuts = np.flatnonzero(speed > JUMP * usual)
    ratio = {int(i): float(speed[i] / usual[i]) for i in cuts}
    stray, explained = set(), set()
    for i in ratio:
        runs = [(i + 1, i + n) for n in range(1, REACH + 1)] + [(i + 1 - n, i) for n in range(1, REACH + 1)]
        for first, last in sorted(runs, key=lambda r: r[1] - r[0]):  # cameras to ignore, fewest first
            a, b = first - 1, last + 1
            if a >= 0 and b < len(centers):
                bridge = np.linalg.norm(centers[b] - centers[a]) / (frames[b] - frames[a])
                if bridge > JUMP * usual[i]:
                    continue
            elif min(first, len(centers) - 1 - last) > 0:
                continue
            # The camera must be off on both sides, unless it is the first or last one.
            sides = [c for c in (a, last) if 0 <= c < len(speed)]
            if all(c in ratio for c in sides):
                stray.update(range(first, last + 1))
                explained.update(range(max(a, 0), last + 1))
                break
    return ratio, sorted(set(ratio) - explained), sorted(stray)


def check(model, database, expected=None, fps=24.0):
    """expected: names of the frames given to SfM. By default, all images in the database."""
    views = read_views(model)
    if expected is None:
        from ..camera.sfm_io import connect

        connection = connect(database)
        expected = [name for (name,) in connection.execute("SELECT name FROM images")]
        connection.close()
    rows = survival(views, verified_pairs(database, STRONG))
    walks, wanted = defaultdict(list), defaultdict(list)
    for name in sorted(views, key=frame_of):
        walks[walk_of(name)].append(name)
    for name in sorted(expected, key=frame_of):
        wanted[walk_of(name)].append(name)
    place = {name: (walk, i) for walk, names in walks.items() for i, name in enumerate(names)}
    near, cross = defaultdict(list), defaultdict(list)
    for a, b, count, kept in rows:
        (u, i), (v, j) = place[a], place[b]
        if u != v:
            cross[tuple(sorted((u, v)))].append((a, b, count, kept))
        elif abs(i - j) <= REACH:
            near[u].append((min(i, j), max(i, j), count, kept))
    report = {"walks": {}, "between_walks": {}}
    fail, warn = [], []
    for walk, names in wanted.items():
        present = walks.get(walk, [])
        frames = np.array([frame_of(n) for n in present])
        coverage = len(present) / len(names)
        entry = {"frames": len(names), "registered": len(present), "breaks": [], "stray_cameras": []}
        report["walks"][walk] = entry
        if coverage < LOWEST_COVERAGE:
            fail.append(f"{walk}: only {len(present)} of {len(names)} frames were placed")
        elif coverage < FULL_COVERAGE:
            warn.append(f"{walk}: {len(present)} of {len(names)} frames were placed")
        if len(present) < 3:
            continue
        ratio, jumps, stray = find_jumps(np.stack([views[n].center for n in present]), frames)
        dead = [(i, j, n, k) for i, j, n, k in near[walk] if k < DEAD * n and not {i, j} & set(stray)]
        seams = []
        for cut in sorted({c for i, j, _, _ in dead for c in range(i, j)}):
            across = [(n, k) for i, j, n, k in near[walk] if i <= cut < j and not {i, j} & set(stray)]
            # A break kills most strong pairs that cross it. A single dead pair is only a warning.
            lost = sum(k < DEAD * n for n, k in across)
            if lost > 1 and 2 * lost > len(across):
                seams.append(cut)

        def when(i):
            return clock(frames[i], fps)

        for cut in sorted(set(jumps) | set(seams)):
            across = [(n, k) for i, j, n, k in near[walk] if i <= cut < j]
            entry["breaks"].append(
                {
                    "from_frame": int(frames[cut]),
                    "to_frame": int(frames[cut + 1]),
                    "time": f"{when(cut)} to {when(cut + 1)}",
                    "jump_times_usual_step": round(ratio[cut], 1) if cut in ratio else None,
                    "matches_across": sum(n for n, _ in across),
                    "matches_that_survived": sum(k for _, k in across),
                    "strongest_lost": max((n for n, k in across if k < DEAD * n), default=0),
                }
            )
        entry["stray_cameras"] = [{"frame": int(frames[i]), "time": when(i)} for i in stray]
        entry["dead_neighbour_pairs"] = len(dead)
        if entry["breaks"]:
            spots = ", ".join(b["time"] for b in entry["breaks"][:12])
            fail.append(f"{walk}: broken at {len(entry['breaks'])} place{'s' * (len(entry['breaks']) > 1)}: {spots}")
        if stray:
            warn.append(f"{walk}: stray cameras at {', '.join(s['time'] for s in entry['stray_cameras'][:12])}")
        elif dead and not entry["breaks"]:
            warn.append(f"{walk}: {len(dead)} strong neighbour pairs did not survive, near {when(dead[0][0])}")
    for (u, v), pairs in sorted(cross.items()):
        lost = [p for p in pairs if p[3] < DEAD * p[2]]
        report["between_walks"][f"{u}-{v}"] = {
            "strong_pairs": len(pairs),
            "did_not_survive": len(lost),
            "examples": [[p[0], p[1], p[2]] for p in sorted(lost, key=lambda p: -p[2])[:5]],
        }
        if 2 * len(lost) > len(pairs):
            fail.append(f"{u} and {v}: {len(lost)} of {len(pairs)} strong matches between them contradict the model")
    status = "fail" if fail else "warn" if warn else "pass"
    return {
        "status": status,
        "problems": fail,
        "warnings": warn,
        "model": str(Path(model).resolve()),
        "images_sha256": model_digest(model),
        **report,
    }
