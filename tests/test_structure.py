"""The structure loss against the formula of the paper, written as plain loops."""

import numpy as np
import torch

from x5splat.splat import structure
from x5splat.splat.train import choosing


def paper(x, y, mask):
    """Wang et al. 2004, equations 13 to 16, one pixel after another. The window is brought to a sum of one over the pixels that count."""
    H, W, colours = x.shape
    c1, c2 = 0.01**2, 0.03**2
    out = np.ones_like(x)
    for r in range(H):
        for c in range(W):
            if not mask[r, c]:
                continue
            w, a, b = [], [], []
            for i in range(-5, 6):
                for j in range(-5, 6):
                    if 0 <= r + i < H and mask[r + i, (c + j) % W]:
                        w.append(np.exp(-(i * i + j * j) / (2 * 1.5**2)))
                        a.append(x[r + i, (c + j) % W])
                        b.append(y[r + i, (c + j) % W])
            w, a, b = np.array(w)[:, None] / np.sum(w), np.array(a), np.array(b)
            ma, mb = (w * a).sum(0), (w * b).sum(0)
            va, vb, ab = (w * (a - ma) ** 2).sum(0), (w * (b - mb) ** 2).sum(0), (w * (a - ma) * (b - mb)).sum(0)
            out[r, c] = (2 * ma * mb + c1) * (2 * ab + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return out


def pictures(H=26, W=30):
    g = np.random.default_rng(0)
    x, y, mask = g.random((H, W, 3)), g.random((H, W, 3)), g.random((H, W)) > 0.2
    mask[10:16, 4:12] = False
    return x, y, mask


def test_same_as_the_paper():
    x, y, mask = pictures()
    got = (
        structure.ssim(torch.from_numpy(x).permute(2, 0, 1), torch.from_numpy(y).permute(2, 0, 1), torch.from_numpy(mask))
        .permute(1, 2, 0)
        .numpy()
    )
    assert np.allclose(got, paper(x, y, mask), atol=1e-12)


def test_equal_pictures_lose_nothing_and_hidden_pixels_do_not_count():
    x, y, mask = map(torch.from_numpy, pictures())
    w = mask.double()
    assert float(structure.structure_loss(x, x, mask, w)) < 1e-9
    z = torch.where(mask[..., None], x, torch.nan)
    assert torch.equal(structure.structure_loss(z, y, mask, w), structure.structure_loss(x, y, mask, w))


def test_pieces_give_the_result_and_gradient_of_the_whole(monkeypatch):
    x, y, mask = map(torch.from_numpy, pictures())
    w = mask * torch.rand(mask.shape, dtype=torch.double, generator=torch.Generator().manual_seed(1))
    a = x.clone().requires_grad_()
    whole = ((1 - structure.ssim(a.permute(2, 0, 1), y.permute(2, 0, 1), mask)).mean(0) * w).sum()
    whole.backward()
    monkeypatch.setattr(structure, "ROWS", 7)
    b = x.clone().requires_grad_()
    pieces = structure.structure_loss(b, y, mask, w)
    (3 * pieces).backward()
    assert torch.allclose(whole, pieces) and torch.allclose(3 * a.grad, b.grad)


def test_photos_that_choose_are_not_in_the_final_score():
    for n in (0, 3, 7, 8, 14, 700):
        held = np.arange(n) * 8
        a, b = choosing(held)
        assert not set(a) & set(b) and sorted([*a, *b]) == held.tolist() and len(a) == (0 if n < 8 else min(16, n // 2))
