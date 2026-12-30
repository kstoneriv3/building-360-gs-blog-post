"""Small C++ and CUDA parts, compiled on this computer on first use and kept in ~/.cache/x5splat."""

import ctypes
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("X5SPLAT_CACHE", Path.home() / ".cache/x5splat"))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(CACHE / "gsplat"))
if shutil.which("g++"):
    os.environ.setdefault("NVCC_CCBIN", shutil.which("g++"))  # nvcc would take gcc, which may have no C++ part
NEWER = "Install CUDA toolkit 12.8 or a newer 12.x (the package of Ubuntu is older) and set CUDA_HOME to its folder, for example /usr/local/cuda-12.8"
CARD = CACHE / "card-kernels.txt"  # "built", or "failed" from the start of the last setup until it succeeds
FLAGS = {
    "ba_lens": ["-fopenmp"],
    "match": ["-ffast-math"],
    "split": [],
    "panorama": ["-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math"],
}  # fast-math only where no number can be infinite
FLOW_HEADERS = ("https://github.com/NVIDIA/NVIDIAOpticalFlowSDK.git", "edb50da3cf849840d680249aa6dbef248ebce2ca")


def compiled(source, command, extra=""):
    """command: list with OUT and SRC in the places of the two files. Compiled again only if the source, the command or the computer changes."""
    source = Path(source)
    key = hashlib.sha256(source.read_bytes() + " ".join(command).encode() + extra.encode()).hexdigest()[:16]
    out = CACHE / f"{source.stem}-{key}.so"
    if not out.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / f"{source.stem}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not out.exists():
                part = out.with_suffix(f".{os.getpid()}")
                r = subprocess.run(
                    [str(part) if c == "OUT" else str(source) if c == "SRC" else c for c in command], capture_output=True, text=True
                )
                if r.returncode:
                    raise SystemExit(f"{source.name} could not be compiled:\n{r.stderr[-2000:]}")
                os.replace(part, out)
    return out


def need(tool, why, hint):
    path = shutil.which(tool)
    if not path:
        raise SystemExit(f"{tool} is needed once, {why}. {hint}")
    return path


def processor():
    try:
        first = Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
    except OSError:
        return ""
    return "\n".join(l for l in first if l.startswith(("model name", "flags")))


def load(name):
    """A CPU kernel of the path solver."""
    gxx = need("g++", "to build the kernels of the path solver", "On Ubuntu: sudo apt install g++")
    return ctypes.CDLL(
        str(
            compiled(
                HERE / "native" / f"{name}.cpp",
                [gxx, "-O3", "-march=native", *FLAGS[name], "-shared", "-fPIC", "SRC", "-o", "OUT"],
                processor(),
            )
        )
    )


def nvcc():
    """The CUDA compiler: $CUDA_HOME first, then /usr/local/cuda, then PATH."""
    for p in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if p and (Path(p) / "bin/nvcc").is_file():
            return str(Path(p) / "bin/nvcc")
    if Path("/usr/local/cuda/bin/nvcc").is_file():
        return "/usr/local/cuda/bin/nvcc"
    return need("nvcc", "to build the GPU kernels", "Install the CUDA toolkit, or set CUDA_HOME")


def compiler_fault(tool, own):
    """What is wrong with this CUDA compiler for a card such as sm_120, and what to do. None: nothing."""
    try:
        known = re.findall(r"\bsm_\d+\b", subprocess.run([tool, "--help"], capture_output=True, text=True, check=True).stdout)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        return f"{tool} cannot be started ({e}). {NEWER}"
    if not known:
        return f"{tool} does not say which cards it knows. {NEWER}"
    return None if own in known else f"{tool} is too old for this card ({own}). {NEWER}"


def flow_headers(download=False):
    where = CACHE / "optical-flow-headers"
    if not (where / "nvOpticalFlowCuda.h").exists():
        if not download:
            raise SystemExit("The header of NVIDIA's optical flow is missing. Run: x5splat setup")
        url, commit = FLOW_HEADERS
        shutil.rmtree(where, ignore_errors=True)
        subprocess.run(["git", "clone", "--quiet", url, str(where)], check=True)
        subprocess.run(["git", "-C", str(where), "checkout", "--quiet", commit], check=True)
    return where


def cuda_include():
    for p in (Path(nvcc()).resolve().parents[1] / "include", Path("/usr/include")):
        if (p / "cuda.h").is_file():
            version = re.search(r"define CUDA_VERSION +(\d+)", (p / "cuda.h").read_text(errors="replace"))
            if version and int(version[1]) >= 13000:
                raise SystemExit(f"CUDA toolkit 13 does not work with this program ({p}). {NEWER}")
            return p
    raise SystemExit("cuda.h was not found. Install the CUDA toolkit, or set CUDA_HOME")


def flow_library():
    gxx = need("g++", "to build the optical flow tool", "On Ubuntu: sudo apt install g++")
    out = compiled(
        HERE / "gpu/flow.cpp",
        [gxx, "-std=c++17", "-O2", f"-I{flow_headers()}", f"-I{cuda_include()}", "-shared", "-fPIC", "SRC", "-o", "OUT"],
    )
    for name in ("libcuda.so.1", "libnvidia-opticalflow.so.1"):
        try:
            ctypes.CDLL(name, ctypes.RTLD_GLOBAL)
        except OSError as e:
            raise SystemExit(
                f"{name} cannot be used ({e}). It is part of the NVIDIA driver. In a container it needs NVIDIA_DRIVER_CAPABILITIES=compute,utility,video"
            ) from None
    lib = ctypes.CDLL(str(out))
    lib.flow_error.restype = ctypes.c_char_p
    return lib


def load_cuda(source, *flags):
    """A GPU kernel, built for the card of this computer."""
    import torch

    major, minor = torch.cuda.get_device_capability(0)
    tool = nvcc()
    if fault := compiler_fault(tool, f"sm_{major}{minor}"):
        raise SystemExit(fault)
    command = [
        tool,
        "--shared",
        "--cudart",
        "shared",
        "-Xcompiler",
        "-fPIC",
        "-O3",
        "-std=c++17",
        f"-arch=sm_{major}{minor}",
        *flags,
        "SRC",
        "-o",
        "OUT",
    ]
    library = Path(tool).resolve().parents[1]
    for sub in ("lib64", "lib"):
        if (library / sub / "libcudart.so").exists():
            command += ["-Xlinker", "-rpath", "-Xlinker", str(library / sub)]
            break
    return ctypes.CDLL(str(compiled(source, command)))
