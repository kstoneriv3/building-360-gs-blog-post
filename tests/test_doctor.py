"""After a setup that failed at the kernels of the card, the doctor must not say Ready."""

from x5splat import build, doctor


def test_failed_setup_is_named(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(build, "CARD", tmp_path / "card-kernels.txt")
    counts = {}
    for state in ("built", "failed", ""):
        build.CARD.write_text(state)
        counts[state] = doctor.check(tmp_path)
        text = capsys.readouterr().out
        assert ("could not be built" in text) == (state == "failed")
        assert ("Ready" in text) == (counts[state] == 0)
    assert counts["failed"] == counts["built"] + 1 and counts[""] == counts["built"]
