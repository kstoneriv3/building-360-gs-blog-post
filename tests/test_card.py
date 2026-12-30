"""Needs an NVIDIA card. Drawing a step in parts must give the same gradients as drawing it at once."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no NVIDIA card", allow_module_level=True)

from x5splat import features, settings
from x5splat.splat.appearance import Appearance
from x5splat.splat.lenses import Pair
from x5splat.splat.train import NF, area_of, gradients


def step(at_once, collect=True, W=512, n=20000, pair=None):
    torch.manual_seed(0)
    x = torch.zeros(n, 59 + NF, device="cuda")
    x[:, :3] = torch.randn(n, 3, device="cuda")
    x[:, 3:7] = torch.randn(n, 4, device="cuda")
    x[:, 7:10] = torch.randn(n, 3, device="cuda") * 0.3 - 3.5
    x[:, 10:] = torch.randn(n, 49 + NF, device="cuda") * 0.2
    app = Appearance(4).cuda()
    for p in app.parameters():
        p.data += torch.randn_like(p) * 0.02
    poses = torch.eye(4, device="cuda").repeat(4, 1, 1)
    poses[:, :3, 3] = torch.randn(4, 3, device="cuda") * 0.1
    color = torch.randint(0, 255, (4, W // 2, W, 3), dtype=torch.uint8, device="cuda")
    mask = torch.rand(4, W // 2, W, device="cuda") > 0.1
    depth = torch.rand(4, W // 2, W, device="cuda") * 2
    tiles = torch.ones(4, W // 32, W // 16, dtype=torch.bool, device="cuda")
    tiles[0, 3] = False
    mask[0, 48:64] = False  # as in a run: a tile is left out only where the mask hides all of it
    g, total, growth = gradients(
        x, app, (None, color, mask, depth, tiles), [0, 1, 2, 3], poses, area_of(W // 2), 3, collect, settings.Settings(), at_once, pair
    )
    return [*g, total, *(growth or ()), *(p.grad for p in app.parameters())]


@pytest.mark.parametrize("at_once", [1, 2])
def test_parts(at_once):
    for a, b in zip(step(4), step(at_once)):
        assert float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-9)) < 1e-3


@pytest.mark.parametrize("at_once", [1, 2])
def test_parts_with_two_lenses(at_once):
    pair = Pair(torch.tensor([0.0, 0, 0.002], device="cuda"))
    for a, b in zip(step(4, pair=pair), step(at_once, pair=pair)):
        assert float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-9)) < 1e-3


def test_two_lenses_at_one_place_are_one_centre():
    """The halves put together, without a distance between them: the same loss and gradients as the whole photo."""
    whole, halves = step(4), step(4, pair=Pair(torch.tensor([0.0, 0, 1e-12], device="cuda")))
    for k, (a, b) in enumerate(zip(whole, halves)):
        assert float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-9)) < 2e-3, k


def test_spherical_sift_finds_the_same_points_in_a_turned_panorama():
    from x5splat.gpu.sphere_sift import SphereSift

    noise = torch.nn.functional.interpolate(
        torch.rand((1, 1, 100, 200), generator=torch.Generator().manual_seed(0)), (800, 1600), mode="bicubic"
    )
    a = (noise[0, 0].clamp(0, 1) * 255).byte().numpy()
    find, mask = SphereSift(), np.full((800, 1600), 255, np.uint8)
    mask[:, :100] = 0
    xy, d = find(a, 500, mask)
    assert xy.shape == (500, 2) and np.allclose((d**2).sum(1), 1, atol=1e-3) and xy[:, 0].min() >= 99.5
    xy2, d2 = find(np.roll(a, 400, 1), 500, np.roll(mask, 400, 1))
    assert np.allclose((xy2[:, 0] - xy[:, 0]) % 1600, 400, atol=0.01) and np.allclose(d, d2, atol=0.01)
    assert find(np.zeros((800, 1600), np.uint8), 500, mask)[0].shape == (0, 2)
    xy3, d3 = features.get(features.SPHERE_CPU)(a, 500, mask)
    # The substitute on the processor finds the same points. A few without a clear direction get another one, and so another descriptor.
    assert np.allclose(xy, xy3, atol=0.01) and (abs(d - d3).max(1) < 0.05).mean() > 0.98


def test_a_stitched_photo_is_drawn_by_the_lens_that_saw_it():
    from x5splat.splat.appearance import parts, picture
    from x5splat.splat.lenses import lens_of, rays

    torch.manual_seed(0)
    step_, pose = torch.tensor([0.0, 0, 0.05], device="cuda"), torch.eye(4, device="cuda")
    v = rays(8, 16, "cuda").reshape(-1, 3)
    v = v[(v @ step_).abs() > 0.01]
    x = torch.zeros(len(v), 75, device="cuda")
    x[:, :3], x[:, 3], x[:, 7:10], x[:, 10], x[:, 11:14] = lens_of(v, step_) + v, 1, -4.0, 5.0, 2.0
    app = Appearance(1).cuda()
    im, alpha = picture(parts(x[:, :59]), torch.zeros(9, 3, device="cuda") - 9, app, pose, 1024, Pair(step_))
    u, w = ((torch.atan2(v[:, 0], v[:, 2]) / (2 * np.pi) + 0.5) * 1024).long() % 1024, ((torch.asin(v[:, 1]) / np.pi + 0.5) * 512).long()
    assert alpha[w, u].min() > 0.9
