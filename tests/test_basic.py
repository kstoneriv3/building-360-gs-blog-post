"""Tests without a graphics card, a video or network weights. Run: python -m pytest tests"""

import re
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from x5splat import clock, command, settings


@pytest.mark.parametrize("fps", ["24", "24000/1001", "25", "30000/1001", "30", "50", "60000/1001"])
def test_ticks_follow_the_time_of_the_file(fps):
    rate, frames = Fraction(fps), 2000
    n = clock.tick_count(frames, rate)
    f = np.array([clock.frame_of_tick(k, rate) for k in range(n)])
    assert f[0] == 0 and f[-1] < frames and (np.diff(f) >= 0).all()
    assert len(set(f[::6])) == len(f[::6])  # quarter-second pictures are different frames


def test_switches():
    assert settings.parse(["gyro=off", "splats=1000000"]).gyro is False
    for bad in (["no_such=1"], ["gyro=maybe"], ["splats=many"], ["photo_width=1000"]):
        with pytest.raises(SystemExit):
            settings.parse(bad)


def test_every_switch_belongs_to_a_stage():
    used = {k for s in command.PATH + command.SPLAT for k in s.switches} | {s.optional for s in command.PATH + command.SPLAT}
    assert {f.name for f in settings.fields(settings.Settings)} == used - {""}


@pytest.fixture
def job(tmp_path, monkeypatch):
    """Two stages that only write files. The second reads the first."""
    code = tmp_path / "x5splat_fake.py"
    code.write_text(
        "import sys, pathlib\np = pathlib.Path(sys.argv[1]); q = p.with_suffix('.count')\n"
        "q.write_text(q.read_text() + 'x' if q.exists() else 'x')\n"
        "if (p.parent / 'break').exists() and p.name == 'b': sys.exit('the reason')\np.write_text('done')\n"
    )
    A = command.Stage("a", "a", "fake", ("{work}/a",), (), ("work/a",))
    B = command.Stage("b", "b", "fake", ("{work}/b",), ("a",), ("work/b",), ("gyro",))
    real = command.subprocess.run
    monkeypatch.setattr(command.subprocess, "run", lambda c, **k: real([sys.executable, str(code), *c[4:]], **k))

    def go(*pairs, **recording):
        r = command.Run(tmp_path / "out", settings.parse(pairs), {"fingerprint": "1", "unit": {}, **recording})
        r.stage(A), r.stage(B)
        count = lambda n: len((r.work / f"{n}.count").read_text())
        return count("a"), count("b")

    go.out = tmp_path / "out"
    return go


def test_finished_stages_are_skipped_and_a_changed_switch_repeats_only_what_depends_on_it(job):
    assert job() == (1, 1)
    assert job() == (1, 1)
    assert job("gyro=off") == (1, 2)
    assert job("gyro=off", fingerprint="2") == (2, 3)


def test_goes_on_after_a_failure_with_its_reason(job):
    (job.out / "work").mkdir(parents=True)
    (job.out / "work/break").touch()
    with pytest.raises(command.Failed, match="the reason"):
        job()
    (job.out / "work/break").unlink()
    assert job() == (1, 2)


def test_other_files_are_refused(tmp_path):
    from x5splat.camera.pictures import describe

    (tmp_path / "x.insv").write_bytes(b"not a recording" * 100)
    with pytest.raises(SystemExit, match="cannot be used"):
        describe(tmp_path / "x.insv", tmp_path / "work")


def test_ordinary_path_starts_undisturbed():
    """The seed of the training must not reach the path solver: there, any seed but 0 disturbs the start on purpose."""
    path = next(s for s in command.PATH if s.name == "path")
    assert settings.Settings().path_seed == 0
    assert "{path_seed}" in path.args and "path_seed" in path.switches and "seed" not in path.switches


def test_guide_for_agents_names_only_what_exists(capsys, monkeypatch):
    """A weak agent follows the guide to the letter: its switches, commands and quoted messages must be real."""
    guide = (Path(command.__file__).parents[1] / "skills/x5splat/SKILL.md").read_text()
    names = {f.name for f in settings.fields(settings.Settings)}
    assert set(re.findall(r"\b([a-z_]{4,})=\d", guide)) <= names
    assert set(re.findall(r"`([a-z_]+)`", guide.split("## 7.")[1].split("##")[0])) <= names
    monkeypatch.setattr(command.sys, "argv", ["x5splat", "--help"])
    with pytest.raises(SystemExit):
        command.main()
    known = capsys.readouterr().out
    assert all(c in known for c in re.findall(r"^x5splat (\w+)", guide, re.M))
    code = "".join(p.read_text() for p in Path(command.__file__).parent.rglob("*.py"))
    for said in re.findall(r"^\| `([^`]+)`", guide.split("## 6.")[1].split("### The splat")[0], re.M):
        for part in re.split(r"\bN%?|\.\.\.", said):
            assert part.strip() in code, said


def test_pictures_keep_all_processes_busy():
    """The video is cut into whole seconds of at most a minute, without a gap; a short one also gives every process work."""
    from x5splat.camera.pictures import SECONDS, piece_ticks
    from x5splat.clock import TICKS

    for seconds in (0.5, 3, 114, 438, 1500):
        for workers in (1, 2, 4):
            n = round(seconds * TICKS)
            size = piece_ticks(n, workers)
            assert size % TICKS == 0 and TICKS <= size <= SECONDS * TICKS
            assert -(-n // size) >= min(workers, -(-n // TICKS))


def failed_path(**more):
    return {
        **dict(verdict="fail", held_returns={}, breaks=[], jumps=0, check="pass", turned=None, reasons=["only 47% of the pairs fit"]),
        **more,
    }


@pytest.mark.parametrize(
    "path, says, hides",
    [
        (
            failed_path(breaks=[["15:08 to 15:09", None, 267, 13]], check="fail"),
            "The camera positions are wrong at 15:08 to 15:09.",
            "may be right",
        ),
        (failed_path(jumps=1), "The camera positions are wrong.", "may be right"),
        (failed_path(cannot_pass="path turned over; at 3:10.00"), "The camera positions are wrong.", "may be right"),
        (failed_path(check="fail"), "only 47%", "The camera positions are wrong"),
        (failed_path(), "The program could not confirm the camera positions. They may be right", "are wrong"),
    ],
)
def test_a_fault_and_a_path_that_is_not_confirmed_have_their_own_words(tmp_path, capsys, path, says, hides):
    r = dict(result="fail", recording="a.insv", reasons=[], stages=[], switches={}, path=path)
    job = SimpleNamespace(sheet=[], out=tmp_path)
    command.make_splat(job, SimpleNamespace(splat_anyway=False, until="splat"), r, [])
    assert command.finish(tmp_path, r) == 1  # the verdict and the exit code stay
    for text in (capsys.readouterr().out, (tmp_path / "result.html").read_text()):
        assert says in text and hides not in text and "only 47%" in text
