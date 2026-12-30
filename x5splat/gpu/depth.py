"""Depth from single pictures, one per second, with MoGe-2 on six views. Distances have no true scale; later stages fit them to the path."""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from ..models import MOGE, local
from . import card
from .charts import Charts, blend

FOV = 104


@torch.inference_mode()
def run(work, faces_at_once=6):
    work = Path(work)
    out = work / "depth"
    out.mkdir(exist_ok=True)
    todo = [
        p for p in sorted((work / "f4").glob("frame_????????.jpg")) if int(p.stem[6:]) % 24 == 0 and not (out / f"{p.name}.npz").exists()
    ]
    if not todo:
        return
    card.start()
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(str(Path(local(MOGE)) / "model.pt")).eval().cuda()
    charts = Charts(fov=FOV)
    cv2.setNumThreads(1)
    for p in todo:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(charts.project(rgb)).cuda().permute(0, 3, 1, 2).float() / 255
        got = [
            model.infer(v, num_tokens=1200, fov_x=x.new_tensor(float(FOV)), apply_mask=False, use_fp16=True) for v in x.split(faces_at_once)
        ]
        z, mask = (torch.cat([g[k].float() for g in got]).cpu().numpy() for k in ("depth", "mask"))
        radial, spread = blend(charts, z, (mask > 0.5) & np.isfinite(z) & (z > 0.05) & (z < 1000))
        part = out / f"{p.name}.part"
        with part.open("wb") as f:
            np.savez_compressed(f, radial=radial.astype(np.float16), uncertainty=spread.astype(np.float16))
        os.replace(part, out / f"{p.name}.npz")
    print("depth", len(todo), "memory GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))


if __name__ == "__main__":
    run(sys.argv[1])
