"""Mask check: a people mask that keeps less than half of the usual share of the picture is refused. Refused and missing masks are filled by carry.py
from the nearest good masks, at most 3 s away. The video is flagged if more than FEW masks are refused, or if one cannot be filled."""

import json
import sys
from pathlib import Path

import numpy as np

from .. import settings
from .data import REFUSED, keep_mask, person_masks

LIMIT, FEW = 0.5, 3


def run(clip):
    person_masks(clip, "people_splat" if settings.load(clip).one_mask_set else "people")
    out = Path(clip) / "refused_masks.json"
    REFUSED[clip] = set()  # judge the masks as they are, not an earlier verdict
    ks = sorted(int(p.stem[6:]) for p in (Path(clip) / "f4").glob("frame_????????.jpg"))
    ks = [k for k in ks if k % 24 == 0]
    sh = {k: float(m.mean()) for k in ks if (m := keep_mask(clip, k)) is not None}
    med = float(np.median(list(sh.values())))
    f = lambda k: f"{k // 1440}:{k // 24 % 60:02d}"
    bad = [k for k in sh if sh[k] < LIMIT * med] if settings.load(clip).mask_check else []
    miss = [k for k in ks if k not in sh]
    good = np.array([k for k in sh if k not in bad])
    none = []
    for k in bad + miss:
        lo, hi = good[(good < k) & (good >= k - 72)], good[(good > k) & (good <= k + 72)]
        src = [f(int(x)) for x in ([lo[-1]] if len(lo) else []) + ([hi[0]] if len(hi) else [])]
        print(
            f"WARNING {f(k)}: mask",
            f"refused, keeps {sh[k]:.2f} against the usual {med:.2f}" if k in sh else "missing",
            "| filled from",
            " and ".join(src) or "NOTHING within 3 s",
        )
        if not src:
            none.append(k)
    low = sorted(sh.items(), key=lambda x: x[1])[:3]
    print(
        f"{len(sh)} masks, usual share {med:.2f}, refused {len(bad)}, missing {len(miss)}, cannot fill {len(none)}; lowest three",
        [(f(k), round(v / med, 2)) for k, v in low],
        "of usual",
        flush=True,
    )
    if len(bad) > FEW or none:
        print(f"FLAG {len(bad)} masks refused, {len(none)} cannot be filled. Look at the masks before trusting this clip.", flush=True)
    json.dump(dict(limit=LIMIT, usual=med, refused=bad, missing=miss, unfilled=none, flag=len(bad) > FEW or bool(none)), open(out, "w"))


if __name__ == "__main__":
    run(sys.argv[1])
