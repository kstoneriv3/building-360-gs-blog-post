"""The plain command, with nothing typed but the video and the folder, must run what was tested.

TESTED lists the values of the runs that were judged. A default may change only together with this table, after a new test."""

import json
from types import SimpleNamespace

from x5splat import command, settings
from x5splat.camera import pictures

TESTED = dict(
    # path
    descriptor="sphere_cuda",
    features_per_picture=3000,
    mask_check=True,
    gyro=True,
    gravity=True,
    flow=True,
    fine_correction=True,
    split_tracks=True,
    stitch_mask_deg=0.0,
    turn_pictures=True,
    steady_motion=True,
    size_block_s=20,
    return_links=True,
    sky_free_links=True,
    link_guard_percent=2.0,
    gyro_check_deg=20.0,
    turned_check=True,
    drift_free_start=True,
    leave_out_slipped_links=True,
    second_solve_percent=10.0,
    gyro_everywhere=True,
    gyro_far_deg=3.0,
    lens_distance_mm=32.0,
    path_seed=0,
    # splat
    one_mask_set=False,
    fitted_depth=True,
    matched_start_points=True,
    colour_per_photo=True,
    depth_loss=True,
    structure_loss=0.0,
    keep_best=True,
    splats=0,
    draws_per_photo=65,
    least_steps=0,
    photo_width=3840,
    hold_out_every=8,
    seed=42,
)
ARGUMENTS = {
    "camera.pictures": ["WORK", "f4,wide", "2"],
    "gpu.flow": ["WORK"],
    "gpu.people": ["WORK"],
    "gpu.depth": ["WORK"],
    "path.check_sync": ["WORK"],
    "path.maskrule": ["WORK"],
    "path.carry": ["WORK"],
    "path.flowfit": ["WORK"],
    "path.frames": ["WORK"],
    "path.audit": ["WORK"],
    "path.run": ["WORK", "PATH", "0"],
    "path.score": ["WORK", "PATH"],
    "splat.scene": ["WORK", "PATH", "SCENE"],
    "splat.points depth": ["SCENE", "WORK", "depth"],
    "splat.points thin": ["SCENE", "WORK", "thin"],
    "splat.train": ["SCENE", "WORK", "TRAIN"],
    "splat.export": ["SCENE", "WORK", "TRAIN", "SPLAT"],
}


def test_plain_command_runs_what_was_tested(tmp_path, monkeypatch, capsys):
    out = (tmp_path / "out").resolve()
    folders = {
        str(out / "work/scene"): "SCENE",
        str(out / "work/train"): "TRAIN",
        str(out / "work"): "WORK",
        str(out / "path"): "PATH",
        str(out / "splat"): "SPLAT",
    }
    seen, given = {}, {}

    def describe(recording, work, calibration):
        given["calibration"] = calibration
        work.mkdir(parents=True)
        return dict(ticks=2400, fps="24", fingerprint="1", unit={})

    def stage(line, **_):
        """Writes the results of a stage without doing its work, and notes what it was given."""
        i = next(i for i, a in enumerate(line) if a.startswith("x5splat.") and a != "x5splat.gpu.watched")
        name, args = line[i].removeprefix("x5splat."), line[i + 1 :]
        got = [folders.get(a, a) for a in args]
        seen[f"{name} {got[-1]}" if name == "splat.points" else name] = got, json.loads((out / "work/settings.json").read_text())
        for m in next(
            s.makes for s in command.PATH + command.SPLAT if s.module == name and (name != "splat.points" or s.args[-1] == args[-1])
        ):
            p = out / m
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}") if p.suffix else p.mkdir(exist_ok=True)
        if name == "path.score":
            (out / "path/score.json").write_text('{"verdict": "pass", "reasons": []}')
        if name == "splat.export":
            (out / "splat/score.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pictures, "describe", describe)
    monkeypatch.setattr(command.subprocess, "run", stage)
    monkeypatch.setattr(command.sys, "argv", ["x5splat", "run", "walk.insv", str(out)])
    for name in ("X5SPLAT_GPU_PREFIX", "X5SPLAT_CPU_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("X5SPLAT_WORKERS", "4")
    try:
        command.main()
    except SystemExit as e:
        assert e.code == 0, capsys.readouterr().out
    assert given["calibration"] is None
    assert {n: a for n, (a, _) in seen.items()} == ARGUMENTS
    for name, (_, on) in seen.items():
        assert on == TESTED, name
    assert vars(settings.load(out / "work")) == TESTED  # what a stage really reads
