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


def test_a_compiler_that_does_not_know_the_card_is_named(tmp_path):
    def nvcc(text):
        p = tmp_path / "nvcc"
        p.write_text(f"#!/bin/sh\n{text}\n")
        p.chmod(0o755)
        return build.compiler_fault(str(p), "sm_120")

    assert nvcc("echo \"'sm_90','sm_90a','sm_120','sm_121'.\"") is None
    for text, says in (("echo \"'sm_90','sm_90a'.\"", "too old"), ("echo nothing", "does not say"), ("exit 1", "cannot be started")):
        assert says in nvcc(text) and "12.8" in nvcc(text)
    assert "cannot be started" in build.compiler_fault(str(tmp_path / "missing"), "sm_120")


def test_doctor_says_fix_for_such_a_compiler(tmp_path, monkeypatch, capsys):
    import torch

    card = type("Card", (), dict(name="RTX", major=12, minor=0, total_memory=2**35))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: card)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_120"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2**35, 2**35))
    monkeypatch.setattr(doctor.card, "memory", lambda: 8.0)
    monkeypatch.setattr(build, "nvcc", lambda: "/some/nvcc")
    for fault, line in ((None, "ok   CUDA compiler: /some/nvcc"), ("too old", "FIX  CUDA compiler: too old")):
        monkeypatch.setattr(build, "compiler_fault", lambda tool, own: fault)
        doctor.check(tmp_path)
        assert line in capsys.readouterr().out


def test_cuda_13_is_refused(tmp_path, monkeypatch):
    import pytest

    (tmp_path / "bin").mkdir()
    (tmp_path / "include").mkdir()
    monkeypatch.setattr(build, "nvcc", lambda: str(tmp_path / "bin/nvcc"))
    for number, works in ((12080, True), (12090, True), (13050, False)):
        (tmp_path / "include/cuda.h").write_text(f"#define CUDA_VERSION {number}\n")
        if works:
            assert build.cuda_include() == tmp_path / "include"
        else:
            with pytest.raises(SystemExit, match="13 does not work.*12.8"):
                build.cuda_include()
