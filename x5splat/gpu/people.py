"""People masks, one per second, with SAM 3. White keeps. Two sets from one pass over each picture:
people/        for the path: person, camera operator, selfie stick, person shadow, from 50% certainty
people_splat/  for the splat: without the words 'selfie stick', which also hides poles and railings, from 40% certainty"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..models import SAM3, local
from . import card

WORDS = ("person", "camera operator", "selfie stick", "person shadow")
SETS = {"people": (WORDS, 0.5), "people_splat": (tuple(w for w in WORDS if w != "selfie stick"), 0.4)}
EDGE = 2  # pixels of the network's own mask added around every find


def write(path, keep):
    part = path.with_suffix(".part.png")
    cv2.imwrite(str(part), keep.astype(np.uint8) * 255)
    os.replace(part, path)


def grown(masks, size):
    m = F.max_pool2d((masks > 0.5).float()[None], 2 * EDGE + 1, stride=1, padding=EDGE)
    return (F.interpolate(m, size=size, mode="nearest")[0] > 0.5).any(0)


@torch.inference_mode()
def run(work):
    from transformers import Sam3Model, Sam3Processor

    work = Path(work)
    todo = [
        p
        for p in sorted((work / "f4").glob("frame_????????.jpg"))
        if int(p.stem[6:]) % 24 == 0 and not all((work / s / f"{p.name}.png").exists() for s in SETS)
    ]
    for s in SETS:
        (work / s).mkdir(exist_ok=True)
    if not todo:
        return
    card.start()
    where = local(SAM3)
    model = Sam3Model.from_pretrained(where).eval().cuda()
    processor = Sam3Processor.from_pretrained(where)
    text = [processor(text=[w], return_tensors="pt").to("cuda") for w in WORDS]
    for p in todo:
        rgb = cv2.imread(str(p))[..., ::-1].copy()
        size = rgb.shape[:2]
        pixels = processor(images=[torch.from_numpy(rgb).permute(2, 0, 1)], return_tensors="pt")["pixel_values"].cuda()
        found = {s: torch.zeros(size, dtype=torch.bool, device="cuda") for s in SETS}
        with torch.autocast("cuda", torch.float16):
            seen = model.get_vision_features(pixel_values=pixels)
            for word, t in zip(WORDS, text):
                out = model(vision_embeds=seen, input_ids=t["input_ids"], attention_mask=t["attention_mask"])
                score, masks = out.pred_logits[0].sigmoid(), out.pred_masks[0].sigmoid()
                for s, (words, least) in SETS.items():
                    if word in words and (score > least).any():
                        found[s] |= grown(masks[score > least], size)
        for s in SETS:
            write(work / s / f"{p.name}.png", ~found[s].cpu().numpy())
    print("people masks", len(todo), "memory GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))


if __name__ == "__main__":
    run(sys.argv[1])
