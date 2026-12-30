"""The two lenses of the camera in the scene. Each photo is seen from two places, and each lens shows only its own half of the panorama.

`step` is the way from the middle of the camera to the front lens, in the camera's axes and scene units; the back lens lies opposite.
None: one centre for the whole photo."""

import math

import torch


def of_scene(z, device="cuda"):
    """Step of a scene.npz, or None."""
    return torch.from_numpy(z["lens_step"]).float().to(device) if "lens_step" in z else None


def lens_of(v, step):
    """Place of the lens that sees along v (camera axes), from the middle of the camera. Works for arrays of torch and of numpy."""
    front = (v @ step > 0)[..., None]
    return front * step - ~front * step


def rays(H, W, device):
    la, lo = (
        (torch.arange(H, device=device) + 0.5 - H / 2) * (math.pi / H),
        (torch.arange(W, device=device) + 0.5 - W / 2) * (2 * math.pi / W),
    )
    return torch.stack((la.cos()[:, None] * lo.sin(), la.sin()[:, None].expand(H, W), la.cos()[:, None] * lo.cos()), -1)


class Pair:
    """Splits photos into the halves of the two lenses and puts them together again."""

    def __init__(self, step):
        self.step, self.kept = step, {}

    def half(self, W):
        """(2, W / 2, W): what the front lens and what the back lens shows."""
        if W not in self.kept:
            a = rays(W // 2, W, self.step.device) @ self.step > 0
            self.kept[W] = torch.stack((a, ~a))
        return self.kept[W]

    def views(self, poses, mask):
        """(n, 4, 4) to (2n, 4, 4): photo 0 front, photo 0 back, photo 1 front ... And the tiles that each half needs."""
        v = poses.repeat_interleave(2, 0).clone()
        o = poses[:, :3, :3] @ self.step
        v[0::2, :3, 3] += o
        v[1::2, :3, 3] -= o
        m = (mask[:, None] & self.half(mask.shape[2])[None]).flatten(0, 1)
        return v, torch.nn.functional.max_pool2d(m[:, None].float(), 16)[:, 0] > 0

    def join(self, q):
        q = q.view(-1, 2, *q.shape[1:])
        return torch.where(self.half(q.shape[3])[0][None, ..., None], q[:, 0], q[:, 1])
