"""Network weights. They are not part of this package: each is downloaded once, by the user, under its own terms."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Weights:
    name: str
    repo: str
    revision: str | None
    use: str
    terms: str
    page: str
    files: tuple = ()


SAM3 = Weights(
    "SAM 3",
    "facebook/sam3",
    "3c879f39826c281e95690f02c7821c4de09afae7",
    "people masks",
    "SAM License of Meta. You must ask for access on the page and log in with `hf auth login`.",
    "https://huggingface.co/facebook/sam3",
)
MOGE = Weights(
    "MoGe-2",
    "microsoft/moge-2-vits-normal",
    "3e105a1bb4e1b8e432f7533703854b9397fd8905",
    "depth",
    "CC BY-NC-SA 4.0: not for commercial use.",
    "https://huggingface.co/microsoft/moge-2-vits-normal",
    ("model.pt",),
)
ALL = (SAM3, MOGE)


def local(w, download=False):
    """Folder of the weights in the Hugging Face cache. Never downloads unless asked to: the terms must be read first."""
    own = os.environ.get("X5SPLAT_" + w.name.split("-")[0].replace(" ", "").upper())  # X5SPLAT_SAM3, X5SPLAT_MOGE: a folder with the files
    if own:
        return own
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(w.repo, revision=w.revision, allow_patterns=list(w.files) or None, local_files_only=not download)
    except Exception as e:
        if download:
            raise SystemExit(f"{w.name} could not be downloaded from {w.page}: {type(e).__name__}. {w.terms}") from None
        raise SystemExit(
            f"{w.name} ({w.use}) is not on this computer. Read its terms at {w.page}, then run: x5splat setup --accept-model-terms"
        ) from None
