"""What may differ from photo to photo: a small colour change of every splat and of the sky, from one learned code per photo."""

import math

import torch
from torch.nn.functional import interpolate

NF = 16  # learned numbers per splat that the network reads
CODE = 32  # learned numbers per photo


def basis(q):
    x, y, z = q.unbind(-1)
    return torch.stack((torch.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - z * z, 3 * y * y - 1), -1)


class Appearance(torch.nn.Module):
    def __init__(self, photos):
        super().__init__()
        nn = torch.nn
        self.skyc = nn.Parameter(torch.zeros(9, 3))
        self.e = nn.Parameter(torch.randn(photos, CODE) * 0.01)
        self.net = nn.Sequential(nn.Linear(CODE + NF, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 12))
        self.skynet = nn.Linear(CODE, 27)
        for l in (self.net[-1], self.skynet):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def optimizer(self, on=True):
        groups = [dict(params=[self.skyc], lr=0.001)]
        if on:
            groups += [dict(params=[self.e], lr=0.005), dict(params=[*self.net.parameters(), *self.skynet.parameters()], lr=0.001)]
        return torch.optim.Adam(groups, eps=1e-8)

    def field(self, R, H, W):
        sh, sw = H // 8, W // 8
        la = (torch.arange(sh, device=R.device) + 0.5 - sh / 2) * (math.pi / sh)
        lo = (torch.arange(sw, device=R.device) + 0.5 - sw / 2) * (2 * math.pi / sw)
        ray = torch.stack((la.cos()[:, None] * lo.sin()[None], la.sin()[:, None].expand(sh, sw), la.cos()[:, None] * lo.cos()[None]), -1)
        return basis(torch.einsum("ij,hwj->hwi", R, ray))

    def paint(self, c, R, H, W):
        return interpolate((self.field(R, H, W) @ c).sigmoid().permute(2, 0, 1)[None], size=(H, W), mode="bilinear", align_corners=False)[
            0
        ].permute(1, 2, 0)

    def sky(self, i, R, H, W):
        return self.paint(self.skyc + self.skynet(self.e[i]).view(9, 3), R, H, W)


def parts(x):
    return dict(
        means=x[:, :3].contiguous(),
        quats=x[:, 3:7].contiguous(),
        scales=x[:, 7:10].contiguous(),
        opacities=x[:, 10].contiguous(),
        sh0=x[:, 11:14].reshape(-1, 1, 3).contiguous(),
        shN=x[:, 14:59].reshape(-1, 15, 3).contiguous(),
    )


@torch.no_grad()
def average(x, app, train):
    """Ordinary splats (n, 59) and the nine sky colours, at the average look of the training photos."""
    e = app.e[torch.as_tensor(train, device=x.device)].mean(0)
    y = x[:, :59].clone()
    for k in range(0, len(x), 1_000_000):
        s = slice(k, k + 1_000_000)
        f = x[s, 59:]
        d = app.net(torch.cat((f, e.expand(len(f), -1)), 1))
        y[s, 11:14] += d[:, :3]
        y[s, 14:23] += 0.5 * d[:, 3:]
    return y, app.skyc + app.skynet(e).view(9, 3)


@torch.no_grad()
def picture(p, sky, app, pose, W, pair=None):
    """pair: as the camera takes it, from the places of its two lenses. Without: from one place."""
    from .render import draw

    if pair is None:
        c, al, _ = draw(p, pose[None], W)
    else:
        views, tiles = pair.views(pose[None], torch.ones((1, W // 2, W), dtype=torch.bool, device=pose.device))
        c, al, _ = draw(p, views, W, tiles=tiles)
        c, al = pair.join(c), pair.join(al)
    al = al[0, ..., 0]
    s = app.paint(sky, pose[:3, :3], W // 2, W)
    return (c[0, ..., :3] + (1 - al[..., None]) * s).clamp(0, 1), al
