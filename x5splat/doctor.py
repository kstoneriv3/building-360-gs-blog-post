"""Checks a computer before the first run. Every line says ok, note or FIX, and FIX lines say what to do."""

import os
import platform
import shutil

from . import build, models
from .gpu import card


def check(where="."):
    """Prints the lines and returns how many need a repair."""
    bad = 0

    def say(kind, text):
        nonlocal bad
        bad += kind == "FIX"
        print(f"{kind:5}{text}")

    good = platform.system() == "Linux" and platform.machine() == "x86_64"
    say(
        "ok" if good else "FIX",
        f"system: {platform.system()} {platform.machine()}" + ("" if good else ". Linux on an x86-64 processor is needed"),
    )
    if "microsoft" in platform.release().lower():
        say("note", "this is WSL: not tested yet. Look below whether optical flow can be used")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    say("ok" if ram >= 15 else "note", f"memory: {ram:.0f} GB" + ("" if ram >= 15 else ". A 25-minute walk used 13 GB. Use a short video"))
    if 15 <= ram < 30:
        say("note", "a long walk or a place with much fine detail can need 18 GB of memory")
    free = shutil.disk_usage(where).free / 1e9
    say(
        "ok" if free > 20 else "FIX",
        f"free disk here: {free:.0f} GB. A run needs about 1 GB per minute of video for short walks"
        + ("" if free > 20 else ". Free some space or use another disk"),
    )
    own = None
    try:
        import torch

        if not torch.cuda.is_available():
            say("FIX", "graphics card: PyTorch cannot use one. Check that `nvidia-smi` works; then the driver must support CUDA 12.8")
        else:
            p, arch = torch.cuda.get_device_properties(0), torch.cuda.get_arch_list()
            own = f"sm_{p.major}{p.minor}"
            say(
                "ok" if own in arch else "FIX",
                f"graphics card: {p.name}, {own}"
                + (
                    ""
                    if own in arch
                    else f". This PyTorch supports {', '.join(arch)}. Cards before RTX 20 lack the optical flow unit this program needs"
                ),
            )
            gib = card.memory()
            say(
                "ok" if gib >= 7.4 else "FIX",
                f"card memory: {gib:.1f} GiB"
                + (
                    f" may be used, of {p.total_memory / card.GIB:.0f} GiB (limit X5SPLAT_GPU_GIB)"
                    if "X5SPLAT_GPU_GIB" in os.environ
                    else ""
                )
                + ("" if gib >= 7.4 else ". 8 GiB is the smallest card this was made for"),
            )
            now = torch.cuda.mem_get_info()[0] / card.GIB
            if now < 6.5:
                say("FIX", f"only {now:.1f} GiB of the card are free now. Close other programs that use it")
    except Exception as e:
        say("FIX", f"graphics card: {e}")
    for tool, how in (("g++", "sudo apt install g++"), ("git", "sudo apt install git")):
        say("ok" if shutil.which(tool) else "FIX", tool + ("" if shutil.which(tool) else f" is missing: {how}"))
    try:
        tool = build.nvcc()
        fault = own and build.compiler_fault(tool, own)
        say("FIX" if fault else "ok", f"CUDA compiler: {fault or tool}")
        build.cuda_include()
        build.flow_library()
        say("ok", "optical flow of the card can be used")
    except SystemExit as e:
        say("FIX", str(e).splitlines()[0])
    state = build.CARD.read_text() if build.CARD.exists() else ""
    say(
        {"built": "ok", "failed": "FIX"}.get(state, "note"),
        {
            "built": "kernels for the graphics card",
            "failed": "the kernels for the graphics card could not be built. Run x5splat setup again and read its message",
        }.get(state, "kernels for the graphics card: not built yet. x5splat setup builds them; otherwise the first run does"),
    )
    for w in models.ALL:
        try:
            models.local(w)
            say("ok", f"network weights: {w.name}")
        except SystemExit:
            say(
                "FIX",
                f"network weights: {w.name} is missing. {w.terms} Page: {w.page}. A person must agree; then: x5splat setup --accept-model-terms",
            )
    print("Ready" if not bad else f"{bad} to repair")
    return bad
