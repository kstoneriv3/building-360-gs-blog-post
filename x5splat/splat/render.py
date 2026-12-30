"""Draws splats as a panorama: every splat is projected onto the sphere, not onto flat views. Several photos can be drawn at once.

The rasteriser is gsplat's. Three small kernels do the rest: projection with its gradient, colour, and the copies of splats that cross the
left or right edge of the panorama."""

import ctypes as ct
import math
from pathlib import Path

import torch
from gsplat.cuda import _wrapper as op

from ..build import load_cuda

KERNELS = Path(__file__).with_name("kernels")
BANDS = {0: 0, 1: 3, 2: 8, 3: 15}
TILE = 16
_lib = {}


def kernel(name, function, types):
    if function not in _lib:
        f = getattr(load_cuda(KERNELS / f"{name}.cu"), function)
        f.argtypes, f.restype = types, ct.c_int
        _lib[function] = f
    return _lib[function]


def call(f, *args):
    values = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
    for a in args:
        if isinstance(a, torch.Tensor) and not (a.is_cuda and a.is_contiguous()):
            raise ValueError("A kernel needs contiguous tensors on the card")
    status = f(*values, torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"GPU kernel failed with CUDA error {status}")


class Project(torch.autograd.Function):
    """Position relative to the camera and covariance (world axes) to pixel, pixel covariance (xx, yy, xy) and distance."""

    @staticmethod
    def run(*a):
        call(kernel("project", "angular", [ct.c_int, ct.c_float] + [ct.c_void_p] * 9), *a)

    @staticmethod
    def forward(ctx, p, c, R, width):
        uv, v, d = p.new_empty(len(p), 2), p.new_empty(len(p), 3), p.new_empty(len(p))
        Project.run(len(p), width, p, c, R, uv, v, d, None, None)
        ctx.width = width
        ctx.save_for_backward(p, c, R)
        return uv, v, d

    @staticmethod
    def backward(ctx, uv, v, d):
        p, c, R = ctx.saved_tensors
        gp, gc = torch.empty_like(p), torch.empty_like(c)
        Project.run(len(p), ctx.width, p, c, R, uv.contiguous(), v.contiguous(), d.contiguous(), gp, gc)
        return gp, gc, None, None


class Colour(torch.autograd.Function):
    """Colour of every splat seen from every camera (spherical harmonics up to degree three)."""

    @staticmethod
    def run(*a):
        call(kernel("color", "batch_color", [ct.c_int] * 2 + [ct.c_void_p] * 10), *a)

    @staticmethod
    def forward(ctx, x, c, d, r):
        y = x.new_empty((len(c) * len(x), 3))
        Colour.run(len(x), len(c), x, c, d, r, y, None, None, None, None)
        ctx.save_for_backward(x, c, d, r)
        return y

    @staticmethod
    def backward(ctx, g):
        x, c, d, r = ctx.saved_tensors
        gx, gd, gr = torch.zeros_like(x), torch.empty_like(d), torch.empty_like(r)
        Colour.run(len(x), len(c), x, c, d, r, None, g.contiguous(), gx, gd, gr)
        return gx, None, gd, gr


class Copies(torch.autograd.Function):
    """Append the copies of splats that cross an edge, per photo. Their gradients go back to the originals."""

    @staticmethod
    def forward(ctx, x, idx, dst, batch, extra, shift):
        n, tail = len(x) // batch, x.shape[1:]
        ctx.n = n
        ctx.save_for_backward(idx, dst)
        out = x.new_empty((batch, n + extra, *tail))
        out[:, :n].copy_(x.view(batch, n, *tail))
        out[:, n:].zero_()
        copy = x.index_select(0, idx)
        if shift is not None:
            copy[:, 0].add_(shift)
        out.view(-1, *tail).index_copy_(0, dst, copy)
        return out

    @staticmethod
    def backward(ctx, grad):
        idx, dst = ctx.saved_tensors
        tail = grad.shape[2:]
        base = grad[:, : ctx.n].clone(memory_format=torch.contiguous_format).view(-1, *tail)
        base.index_add_(0, idx, grad.reshape(-1, *tail).index_select(0, dst))
        return base, None, None, None, None, None


@torch.no_grad()
def edges(uv, xx, yy, opacity, d, b, n, width):
    """Half size of every splat in pixels, and which splats need a copy at the other edge."""
    radius = uv.new_empty((n * b, 2), dtype=torch.int32)
    mask = radius.new_empty(b * 2 * ((n + 31) // 32))
    count = torch.empty_like(mask)
    call(
        kernel("seams", "seam_bounds", [ct.c_int] * 3 + [ct.c_void_p] * 8 + [ct.c_int, ct.c_void_p]),
        b,
        n,
        width,
        uv,
        xx,
        yy,
        opacity,
        d,
        radius,
        mask,
        count,
        1,
    )
    end = count.cumsum(0, dtype=torch.int32)
    ends = end.view(b, -1)[:, -1]
    extra, size = torch.stack((ends.diff(prepend=ends.new_zeros(1)).max(), ends[-1])).tolist()
    idx = uv.new_empty(size, dtype=torch.long)
    dst, shift = torch.empty_like(idx), uv.new_empty(size)
    if size:
        call(kernel("seams", "seam_indices", [ct.c_int] * 4 + [ct.c_void_p] * 6), b, n, width, n + extra, mask, end, idx, dst, shift)
    return radius, idx, dst, extra, shift


def draw(p, poses, width, degree=3, tiles=None, collect=False, own=None):
    """p: means, quats, scales (log), opacities (logit), sh0, shN. poses: world from camera, (b, 4, 4).
    tiles: (b, rows, columns) bool, False tiles stay empty. own: adds the colour of each photo. Returns colour + distance, alpha and growth statistics."""
    n, b = len(p["means"]), len(poses)
    C = poses[:, :3, 3]
    cov, _ = op.quat_scale_to_covar_preci(p["quats"], p["scales"].exp(), compute_preci=False)
    opacity = p["opacities"].sigmoid()
    uv, v, d = [torch.cat(s) for s in zip(*[Project.apply(p["means"] - C[i], cov, poses[i, :3, :3].contiguous(), width) for i in range(b)])]
    xx, yy, xy = v[:, 0] + 0.3, v[:, 1] + 0.3, v[:, 2]
    det = (xx * yy - xy.square()).clamp_min(1e-10)
    conic = torch.stack((yy, -xy, xx), 1) / det[:, None]
    a = opacity.expand(b, n).reshape(-1)
    radius, idx, dst, extra, shift = edges(uv, xx, yy, a, d, b, n, width)
    growth = None
    if collect:
        with torch.no_grad():
            full = (3.34 * torch.stack((xx, yy), -1).sqrt()).ceil().clamp_max(width).int()
            full[(a < 1 / 255) | (d < 1e-4)] = 0
        uv.retain_grad()
        growth = dict(uv=uv, radius=full, distance=d.detach(), batch=b, width=width)

    def rep(x, by=None):
        return Copies.apply(x, idx, dst, b, extra, by)

    means, rr, dd = rep(uv, shift), rep(radius), rep(d)
    tw, th = width // TILE, width // (2 * TILE)
    _, labels, ids = op.isect_tiles(means, rr, dd, TILE, tw, th)
    offsets = op.isect_offset_encode(labels, b, tw, th).reshape(b, th, tw)
    del labels
    shN = p["shN"] if degree == 3 else p["shN"] * (torch.arange(15, device=uv.device) < BANDS[degree])[None, :, None]
    rgb = Colour.apply(p["means"], C.contiguous(), p["sh0"], shN)
    if own is not None:
        rgb = own(rgb)
    rgb = torch.cat(((rgb + 0.5).clamp_min(0), d[:, None]), -1)
    color, alpha = op.rasterize_to_pixels(means, rep(conic), rep(rgb), rep(a), width, width // 2, TILE, offsets, ids, masks=tiles)
    if tiles is not None:
        # gsplat 1.5.3 leaves old memory in the alpha of skipped tiles. `.data`: its gradient skips the same tiles and never reads these values.
        off = ~tiles.bool()[:, :, None, :, None, None]
        for x in (color, alpha):
            x.data.view(b, th, TILE, tw, TILE, -1).masked_fill_(off, 0)
    return color, alpha, growth


@torch.no_grad()
def growth_signal(g, halves=False):
    """After backward: how strongly each splat wants to move (loss per radian, summed over photos), in how many photos, and its largest half size in radians.
    halves: every two views are the two halves of one photo; their gradients are added first."""
    uv, radius, d, b, width = g["uv"], g["radius"], g["distance"], g["batch"], g["width"]
    f = width / (2 * math.pi)
    y = uv[:, 1]
    c = ((y - width / 4) / f).cos()
    ok = (
        (radius > 0).all(-1)
        & (d * c > 1e-7)
        & (d >= 1e-4)
        & (y > radius[:, 1])
        & (width / 2 - y > radius[:, 1])
        & (radius[:, 0] < width / 2)
        & torch.isfinite(d)
        & torch.isfinite(uv).all(-1)
        & torch.isfinite(uv.grad).all(-1)
    )
    factor = torch.stack((torch.where(ok, c, 1), torch.ones_like(c)), -1) / f
    grad = torch.where(ok[:, None], uv.grad / factor, 0).reshape(b, -1, 2)
    size = torch.where(ok[:, None], radius * factor, 0).reshape(b, -1, 2)
    ok = ok.view(b, -1)
    if halves:
        grad, ok = grad.view(b // 2, 2, -1, 2).sum(1), ok.view(b // 2, 2, -1).any(1)
    return grad.norm(dim=-1).sum(0), ok.sum(0), size.amax((0, 2))
