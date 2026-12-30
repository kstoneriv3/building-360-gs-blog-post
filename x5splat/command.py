"""One command: from an .insv file to camera poses and a splat. It says pass, warning or fail, and why, and goes on where it stopped."""

import argparse
import fcntl
import hashlib
import html
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

from . import __version__, build, features, places, settings  # build also sets the variables of the CUDA compiler

CORES = os.cpu_count() or 2


@dataclass(frozen=True)
class Stage:
    name: str  # folder-safe
    says: str  # what the user reads
    module: str
    args: tuple  # {work} {path} {scene} {train} {splat} are filled in
    needs: tuple  # stages whose results it reads
    makes: tuple  # in WORK or OUT; removed before the stage starts anew with other settings
    switches: tuple = ()  # settings that change its result
    gpu: bool = False
    threads: int = 1  # of the linear algebra library
    optional: str = ""  # runs only if this switch is on


PATH = (
    Stage(
        "pictures",
        "pictures from the video",
        "camera.pictures",
        ("{work}", "f4,wide", "{workers}"),
        (),
        ("work/f4", "work/wide", "work/seam.png"),
    ),
    Stage("flow", "movement between pictures", "gpu.flow", ("{work}",), ("pictures",), ("work/flow4.npy",), gpu=True),
    Stage("people", "people masks", "gpu.people", ("{work}",), ("pictures",), ("work/people", "work/people_splat"), gpu=True),
    Stage("depth", "depth from single pictures", "gpu.depth", ("{work}",), ("pictures",), ("work/depth",), gpu=True),
    Stage("clock", "gyro against pictures", "path.check_sync", ("{work}",), ("pictures", "people"), ("work/sync_rot.npz",)),
    Stage(
        "masks",
        "check of the people masks",
        "path.maskrule",
        ("{work}",),
        ("people",),
        ("work/masks", "work/refused_masks.json"),
        ("mask_check", "one_mask_set", "stitch_mask_deg"),
    ),
    Stage(
        "carry", "masks and depth for all pictures", "path.carry", ("{work}",), ("flow", "depth", "masks", "clock"), ("work/carried.npz",)
    ),
    Stage("motion", "motion between pictures", "path.flowfit", ("{work}",), ("carry",), ("work/motion.npz",)),
    Stage(
        "features",
        "choice of pictures and features",
        "path.frames",
        ("{work}",),
        ("motion",),
        ("work/features.npz", "work/turns"),
        ("descriptor", "features_per_picture", "turn_pictures"),
    ),
    Stage("returns", "places seen twice", "path.audit", ("{work}",), ("features",), ("work/returns.npz",)),
    Stage(
        "path",
        "camera pose estimation",
        "path.run",
        ("{work}", "{path}", "{path_seed}"),
        ("returns",),
        ("path",),
        (
            "gyro",
            "gravity",
            "flow",
            "fine_correction",
            "split_tracks",
            "steady_motion",
            "size_block_s",
            "return_links",
            "sky_free_links",
            "link_guard_percent",
            "gyro_check_deg",
            "turned_check",
            "gyro_everywhere",
            "gyro_far_deg",
            "lens_distance_mm",
            "drift_free_start",
            "leave_out_slipped_links",
            "second_solve_percent",
            "path_seed",
        ),
        threads=4,
    ),
    Stage(
        "path-check",
        "check of the path",
        "path.score",
        ("{work}", "{path}"),
        ("path",),
        ("path/score.json", "work/held_matches.npz", "work/lk_dirs.npz"),
    ),
)
JOIN = (  # after PATH of every walk; its results take the place of PATH
    Stage("join-search", "places that two walks share", "path.join", ("{work}", "search"), (), ("work/found",)),
    Stage(
        "join-place",
        "place of the walks in each other",
        "path.join",
        ("{work}", "place"),
        ("join-search",),
        ("work/placed.pkl", "work/placed.json"),
    ),
    Stage(
        "join-solve",
        "camera poses of all walks together",
        "path.join",
        ("{work}", "solve", "{path}"),
        ("join-place",),
        ("path", "work/f4", "work/turns", "work/wide", "work/masks", "work/people_splat", "work/depth"),
        threads=4,
    ),
    Stage("path-check", "check of the join", "path.join_check", ("{work}", "{path}"), ("join-solve",), ("path/score.json",)),
)
SPLAT = (
    Stage(
        "scene",
        "depth fitted to the path",
        "splat.scene",
        ("{work}", "{path}", "{scene}"),
        ("path-check",),
        ("work/scene",),
        ("fitted_depth", "hold_out_every"),
    ),
    Stage(
        "match",
        "surfaces matched between photos",
        "splat.points",
        ("{scene}", "{work}", "depth"),
        ("scene",),
        ("work/scene/sweep",),
        gpu=True,
        optional="matched_start_points",
    ),
    Stage(
        "start",
        "first splats",
        "splat.points",
        ("{scene}", "{work}", "thin"),
        ("scene", "match"),
        ("work/scene/start.npz",),
        ("matched_start_points", "splats"),
        gpu=True,
    ),
    Stage(
        "train",
        "training of the splats",
        "splat.train",
        ("{scene}", "{work}", "{train}"),
        ("start",),
        ("work/train",),
        ("colour_per_photo", "depth_loss", "structure_loss", "keep_best", "draws_per_photo", "least_steps", "photo_width", "seed"),
        gpu=True,
    ),
    Stage("export", "splat file and score", "splat.export", ("{scene}", "{work}", "{train}", "{splat}"), ("train",), ("splat",), gpu=True),
)


class Failed(Exception):
    pass


def remove(p):
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p)
    else:
        p.unlink(missing_ok=True)


class Run:
    def __init__(self, out, on, recording):
        self.out, self.work, self.on = out, out / "work", on
        self.done = self.work / "done"
        self.logs = out / "logs"
        for d in (self.done, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        self.keys = {
            "": hashlib.sha256(json.dumps([recording["fingerprint"], recording["unit"], __version__], sort_keys=True).encode()).hexdigest()
        }
        workers = os.environ.get("X5SPLAT_WORKERS") or str(max(1, min(8, CORES // 2)))
        self.fill = dict(
            work=self.work,
            path=out / "path",
            scene=self.work / "scene",
            train=self.work / "train",
            splat=out / "splat",
            workers=max(1, int(workers) // 2),
            path_seed=on.path_seed,
        )
        self.sheet = []

    def key(self, s):
        """Changes if the video, a switch of this stage, or anything it reads changes."""
        got = [self.keys[n] for n in (s.needs or ("",))] + [s.name, {k: getattr(self.on, k) for k in s.switches}]
        return hashlib.sha256(json.dumps(got, sort_keys=True).encode()).hexdigest()

    def stage(self, s):
        if s.name == "features" and self.on.descriptor == features.SPHERE:
            s = replace(s, gpu=True, threads=4, says="choice of pictures and spherical SIFT")
        key = self.keys[s.name] = self.key(s)
        if s.optional and not getattr(self.on, s.optional):
            return
        mark, begun = self.done / f"{s.name}.json", self.done / f"{s.name}.begun"
        makes = [self.out / m for m in s.makes]
        if mark.exists():
            old = json.loads(mark.read_text())
            if old["key"] == key and all(m.exists() for m in makes):
                print(f"  {s.says}: done before")
                self.sheet.append(old)
                return
        if not begun.exists() or begun.read_text() != key:
            for m in makes:
                remove(m)
            begun.write_text(key)
        mark.unlink(missing_ok=True)
        print(f"  {s.says} ...", end="", flush=True)
        record = self.work / f"memory-{s.name}.json"
        record.unlink(missing_ok=True)
        args = [a.format(**self.fill) for a in s.args]
        module = f"x5splat.{s.module}"
        command = [sys.executable, "-u", "-m", *(["x5splat.gpu.watched", str(record), module] if s.gpu else [module]), *args]
        env = {**os.environ, "OPENBLAS_NUM_THREADS": str(s.threads), "OMP_NUM_THREADS": str(s.threads if s.threads > 1 else 1)}
        command = (
            shlex.split(os.environ.get("X5SPLAT_GPU_PREFIX" if s.gpu else "X5SPLAT_CPU_PREFIX", "").replace("{stage}", s.name)) + command
        )
        if not s.gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        t0, log = time.time(), self.logs / f"{s.name}.log"
        with log.open("w") as f:
            code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        seconds = round(time.time() - t0)
        lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
        if code:
            print(f" stopped after {seconds} s")
            why = lines[-1] if lines else f"exit code {code}"
            if code in (-9, 137):
                why = "the computer ran out of memory, or the program was killed"
            elif any("out of memory" in l.lower() for l in lines[-15:]):  # the last line may be from a queue around the program
                why = "the graphics card ran out of memory"
            raise Failed(f"{s.says}: {why}. Full log: {log}")
        print(f" {seconds} s")
        for l in lines:
            if l.startswith(("WARNING", "NOTE")):
                print("    " + l)
        used = json.loads(record.read_text()) if record.exists() else {}
        row = dict(
            stage=s.name,
            says=s.says,
            key=key,
            seconds=seconds,
            gpu_gib=used.get("gib"),
            gpu_seconds=used.get("seconds"),
            warnings=[l[7:].lstrip(": ") for l in lines if l.startswith("WARNING")],
        )
        mark.write_text(json.dumps(row))
        self.sheet.append(row)


def page(out, r):
    """result.html: the outcome for a person."""
    e, colour = html.escape, {"pass": "#1a7f37", "warning": "#9a6700", "fail": "#cf222e"}[r["result"]]
    rows = "".join(
        f"<tr><td>{e(s['says'])}</td><td>{s['gpu_seconds'] or s['seconds']} s</td><td>{s['gpu_gib'] or ''}</td></tr>" for s in r["stages"]
    )
    switches = "".join(
        f"<tr><td>{e(k)}</td><td>{e({True: 'on', False: 'off'}.get(v, str(v)) if isinstance(v, bool) else str(v))}</td></tr>"
        for k, v in r["switches"].items()
    )
    looks = "".join(f'<p><img src="splat/look/{p.name}" style="width:100%"></p>' for p in sorted((out / "splat/look").glob("*.jpg")))
    why = "".join(f"<li>{e(w)}</li>" for w in r["reasons"])
    unchecked = (
        ""
        if not r.get("not_checked")
        else "<h2>Not checked, because a stitched video has no sensors</h2><ul>"
        + "".join(f"<li>{e(w)}</li>" for w in r["not_checked"])
        + "</ul>"
    )
    b = r.get("broken")
    broken = (
        ""
        if not b
        else "<h2>Where the path is broken</h2>"
        + "".join(
            f"<h3>{e(p['time'])}</h3><p>{e(p['what'])}</p>"
            + (f'<p><img src="{p["picture"]}" style="width:100%"></p>' if p["picture"] else "")
            for p in b["places"]
        )
        + (
            "<p>Orange frame: the photos on both sides of the break.</p>" + f"<p><b>{e(b['private'])}</b></p>"
            if any(p["picture"] for p in b["places"])
            else ""
        )
        + f"<h3>The rest of the path</h3><p>{e(b['rest'])}</p>"
    )
    (
        out / "result.html"
    ).write_text(f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{e(r["recording"])}</title>
<style>body{{font:16px/1.5 system-ui;max-width:1100px;margin:2em auto;padding:0 1em;color:#1f2328;background:#fff}}td{{padding:2px 16px 2px 0}}</style>
<h1>{e(r["recording"])}: <span style="color:{colour}">{r["result"]}</span></h1>{f"<p><b>{e(r['meaning'])}</b></p>" if r.get("meaning") else ""}<ul>{why}</ul>
{unchecked}
{broken}
{"<h2>Photo, splat, splat from higher up</h2>" + looks if looks else ""}
<h2>Time and graphics memory (GiB)</h2><table>{rows}</table><h2>Switches used</h2><table>{switches}</table>""")


def finish(out, r):
    try:
        r["broken"] = places.explain(out, r.get("path") or {})
    except Exception as e:  # an explanation that cannot be drawn must not hide or change the result
        r["broken"] = None
        print(f"  The broken places could not be drawn: {e!r}")
    r["not_checked"] = (r.get("path") or {}).get("not_checked")
    (out / "result.json").write_text(json.dumps(r, indent=1))
    page(out, r)
    print(f"\n{r['result'].upper()}" + (f"\n{r['meaning']}" if r.get("meaning") else "") + "".join(f"\n  - {w}" for w in r["reasons"]))
    if r["broken"]:
        print("".join(f"\n{p['time']}: {p['what']}" for p in r["broken"]["places"]) + f"\nThe rest: {r['broken']['rest']}")
    if r["not_checked"]:
        print("Not checked, because a stitched video has no sensors:" + "".join(f"\n  - {w}" for w in r["not_checked"]))
    print(f"Details: {out / 'result.html'}")
    return 1 if r["result"] == "fail" else 0


def claim(out, joined=False):
    """Only one run may work in a folder, and one kind of run. Keep what this returns."""
    if (out / "work" / ("recording.json" if joined else "walks.json")).exists():
        raise SystemExit(f"{out} holds the result of {'one walk' if joined else 'joined walks'}. Give another folder")
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"Another run works in {out}") from None
    return lock


def say(recording):
    minutes = recording["ticks"] / 24 / 60
    print(f"  {minutes:.1f} minutes, {float(Fraction(recording['fps'])):.3g} frames per second")
    return minutes


NOT_CONFIRMED = (
    "The program could not confirm the camera positions. They may be right: in places where many parts look alike, photos of different spots "
    "are easily mixed up. To see for yourself, make the splat with --splat-anyway and look for doubled walls."
)


def meaning(path):
    """What a failed path means for the user. A jump, a break or a turn is a fault that was seen. Too few agreeing photo pairs alone only mean that
    the path is not confirmed: in places with equal parts the pairs themselves can be wrong."""
    if path["verdict"] != "fail" or "held_returns" not in path:  # a join has its own words
        return None
    if path["breaks"] or path["jumps"] or path.get("turned") or "turned over" in (path.get("cannot_pass") or ""):
        times = ", ".join(b[0] for b in path["breaks"])
        return f"The camera positions are wrong{' at ' + times if times else ''}."
    return NOT_CONFIRMED if path["check"] != "fail" else None  # too few photos placed: the reason says it


def make_splat(job, a, r, notes):
    """The stages after a judged path, and the result."""
    path = r["path"]
    r["meaning"] = meaning(path)
    if path["verdict"] == "fail" and not a.splat_anyway:
        why = "no splat was made"
        if r["meaning"] != NOT_CONFIRMED:  # that text says it already
            why += ", because it would show the same fault. To make it anyway: --splat-anyway"
        r["reasons"] = path["reasons"] + [why]
        return
    notes += path["reasons"] + [w for s in job.sheet for w in s["warnings"]]
    if a.until == "path":
        r.update(result="warning" if notes and path["verdict"] == "pass" else path["verdict"], reasons=notes)
        return
    before = len(job.sheet)
    for s in SPLAT:
        job.stage(s)
    r["splat"] = json.loads((job.out / "splat/score.json").read_text())
    notes += [w for s in job.sheet[before:] for w in s["warnings"]]
    r.update(result="fail" if path["verdict"] == "fail" else "warning" if notes else "pass", reasons=notes)


def attempt(out, r, work):
    """Do the work and show its result, also after a stop."""
    try:
        work()
    except Failed as e:
        r["reasons"] = [str(e), "run the same command again to go on from here"]
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on from here")
        return 130
    return finish(out, r)


def run(a):
    on, out = settings.parse(a.set), Path(a.out).resolve()
    if len(a.recordings) > 1:
        return run_joined(a, on, out)
    _lock = claim(out)
    from .camera.pictures import describe

    video = Path(a.recordings[0])
    print(f"{video.name} -> {out}")
    recording = describe(video, out / "work", a.calibration)
    if recording.get("video"):
        on = replace(
            on, gyro=False, gravity=False, gyro_everywhere=False, lens_distance_mm=0.0
        )  # the file has neither, and its pictures have no two centres
        print("  A stitched video: no gyro and no accelerometer, so the camera poses rest on the pictures alone")
    elif on.stitch_mask_deg:
        raise SystemExit("stitch_mask_deg is for stitched videos. The edges of an .insv video are always hidden")
    settings.save(out / "work", on)
    r = dict(
        result="fail",
        reasons=[],
        recording=video.name,
        minutes=round(say(recording), 2),
        version=__version__,
        switches=asdict(on),
        stages=[],
    )
    job = Run(out, on, recording)
    r["stages"] = job.sheet

    def work():
        for s in PATH:
            job.stage(s)
        r["path"] = json.loads((out / "path/score.json").read_text())
        print(f"  path: {r['path']['verdict']}")
        make_splat(job, a, r, [recording["note"]] if recording.get("note") else [])

    return attempt(out, r, work)


def run_joined(a, on, out):
    """Several walks of one place: the path of each, then one model of all of them, then one splat. Each walk has its own folder, OUT/walk1 and so on."""
    from .camera.pictures import describe
    from .path.score import only_breaks, only_pairs

    if on.stitch_mask_deg:
        raise SystemExit("stitch_mask_deg is for stitched videos, and those cannot be joined")
    if not (on.gyro and on.gravity):
        raise SystemExit("Walks are joined with gravity as up and each walk's own gyro: leave gyro and gravity on")
    _locks = [claim(out, joined=True)] + [claim(out / f"walk{n + 1}") for n in range(len(a.recordings))]
    on, videos = replace(on, lens_distance_mm=0.0), [Path(p) for p in a.recordings]
    print(f"{' + '.join(v.name for v in videos)} -> {out}\n  Joined walks are solved with one centre for both lenses")
    recordings = [describe(v, out / f"walk{n}/work", a.calibration) for n, v in enumerate(videos, 1)]
    if any(q.get("video") for q in recordings):
        raise SystemExit("Only original .insv videos can be joined: a stitched video has no gyro and no accelerometer")
    if len({q["fingerprint"] for q in recordings}) < len(recordings):
        raise SystemExit("The same video was given twice")
    r = dict(
        result="fail",
        reasons=[],
        recording=" + ".join(v.name for v in videos),
        minutes=0.0,
        version=__version__,
        switches=asdict(on),
        stages=[],
    )

    def work():
        notes, keys, failed, doubtful = [], [], [], set()
        for n, (video, recording) in enumerate(zip(videos, recordings), 1):
            print(f"Walk {n}: {video.name}")
            home = out / f"walk{n}"
            settings.save(home / "work", on)
            r["minutes"] = round(r["minutes"] + say(recording), 2)
            job = Run(home, on, recording)
            try:
                for s in PATH:
                    job.stage(s)
            except Failed as e:
                raise Failed(f"walk {n}: {e}") from None
            finally:
                r["stages"] += [{**q, "says": f"walk {n}: {q['says']}"} for q in job.sheet]
            path = json.loads((home / "path/score.json").read_text())
            print(f"  path: {path['verdict']}")
            said = ([recording["note"]] if recording.get("note") else []) + path["reasons"] + [w for q in job.sheet for w in q["warnings"]]
            if only_pairs(path):
                notes.append(
                    f"walk {n} failed its own check, only by its share of fitting picture pairs. Most misses are at {path['held_returns'].get('worst_minute')}. It has no jump and no break, so the join goes on, and only the check of the join speaks for it. Look there in the splat"
                )
                print(f"  {notes[-1]}")
            elif a.join_doubtful and only_breaks(path):
                doubtful.add(n)
                notes.append(
                    f"walk {n} FAILED its own check: broken at {', '.join(b[0] for b in path['breaks'])}. The join goes on because of --join-doubtful. Look there in the splat"
                )
                print(f"  {notes[-1]}")
            elif path["verdict"] == "fail":
                failed += [f"walk {n}: {w}" for w in path["reasons"]]
            notes += [f"walk {n}: {w}" for w in said]
            keys.append(job.keys["path-check"])
        if failed:
            r["reasons"] = failed + [
                "the walks were not joined, because each must pass its own check first. Leave this walk out, or run it alone to see more"
            ]
            return
        print("All walks")
        job = Run(out, on, dict(fingerprint=keys + sorted(doubtful), unit={}))
        settings.save(out / "work", on)
        (out / "work/walks.json").write_text(
            json.dumps(
                [
                    dict(
                        video=str(v),
                        work=str(out / f"walk{n}/work"),
                        path=str(out / f"walk{n}/path"),
                        ticks=q["ticks"],
                        doubtful=n in doubtful,
                    )
                    for n, (v, q) in enumerate(zip(videos, recordings), 1)
                ],
                indent=1,
            )
        )
        try:
            for s in JOIN:
                job.stage(s)
                if s.name == "join-place" and (refused := json.loads((out / "work/placed.json").read_text())["refused"]):
                    r["reasons"] = refused + [
                        "the walks were not joined. Each has its own camera poses in its folder; run a walk alone for its splat"
                    ]
                    return
            r["path"] = path = json.loads((out / "path/score.json").read_text())
            print(f"  join: {path['verdict']}")
            make_splat(job, a, r, notes)  # what is doubtful in a walk stays doubtful in the joined model
        finally:
            r["stages"] += job.sheet

    return attempt(out, r, work)


def setup(a):
    """Build what must be built, and fetch what the user has agreed to fetch."""
    from . import models

    print("Kernels for the processor ...", flush=True)
    for name in build.FLAGS:
        build.load(name)
    print("Optical flow of the graphics card ...", flush=True)
    build.flow_headers(download=True)
    build.flow_library()
    print("Kernels for the graphics card ...", flush=True)
    build.CARD.write_text("failed")
    prefix = shlex.split(os.environ.get("X5SPLAT_GPU_PREFIX", "").replace("{stage}", "setup"))
    if subprocess.run(prefix + [sys.executable, "-m", "x5splat.gpu.prepare"]).returncode:
        raise SystemExit("The kernels for the graphics card could not be built. The lines above say why")
    build.CARD.write_text("built")
    missing = 0
    for w in models.ALL:
        try:
            models.local(w)
            print(f"{w.name} ({w.use}): here")
        except SystemExit:
            if a.accept_model_terms:
                print(f"{w.name} ({w.use}) ...", flush=True)
                models.local(w, download=True)
            else:
                missing += 1
                print(f"{w.name} ({w.use}) is missing.\n  {w.terms}\n  {w.page}")
    if missing:
        raise SystemExit("Read the terms on these pages. If you agree with them, run: x5splat setup --accept-model-terms")
    print("Ready")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(prog="x5splat", description=__doc__)
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("setup", help="build the kernels and fetch the network weights, once")
    q.add_argument("--accept-model-terms", action="store_true", help="download the weights; you have read and accept their terms")
    q.set_defaults(go=setup)
    q = sub.add_parser("doctor", help="check this computer and say what to repair")
    q.set_defaults(go=lambda a: __import__("x5splat.doctor", fromlist=["check"]).check())
    q = sub.add_parser("look", help="small pictures of a video, to judge the scene before a run. People are not hidden in them")
    q.add_argument("recording", metavar="video")
    q.add_argument("out", help="folder for the pictures")
    q.add_argument("--every", type=float, default=10.0, help="seconds between two pictures")
    q.set_defaults(go=lambda a: __import__("x5splat.look", fromlist=["run"]).run(a.recording, a.out, a.every))
    q = sub.add_parser("run", help="make camera poses and a splat from a video, or from several videos of one place")
    q.add_argument(
        "recordings",
        metavar="video",
        nargs="+",
        help="original .insv file of an Insta360 X5, or a stitched 360-degree video (MP4). Several .insv files of one place are joined into one model",
    )
    q.add_argument("out", help="output folder. The same command goes on after a stop")
    q.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="SWITCH=VALUE",
        help="change a technique, for example --set splats=1000000. See: x5splat switches",
    )
    q.add_argument("--until", choices=("path", "splat"), default="splat")
    q.add_argument(
        "--join-doubtful",
        action="store_true",
        help="several videos: join them even if a walk failed its own check by a break, and by nothing else. The join must still pass its check, and the result is a warning at best",
    )
    q.add_argument("--splat-anyway", action="store_true", help="make a splat even if the path failed its check")
    q.add_argument("--calibration", help="JSON file with measured values of your own camera (optional)")
    q.set_defaults(go=run)
    q = sub.add_parser("switches", help="list every technique and its value")
    q.set_defaults(go=lambda a: print("\n".join(f"{k} = {v}" for k, v in asdict(settings.Settings()).items())))
    a = p.parse_args()
    sys.exit(a.go(a))


if __name__ == "__main__":
    main()
