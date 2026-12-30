"""Structure loss: 1 - SSIM, with people masks.

Source: Wang, Bovik, Sheikh and Simoncelli 2004, "Image quality assessment: from error visibility to structural similarity".
Window 11 x 11 pixels, a bell of 1.5 pixels, K1 = .01, K2 = .03, values from 0 to 1.
The paper weights each window by a bell that sums to one. Here the bell is multiplied by the mask and brought back to a sum of one
(normalised convolution, Knutsson and Westin 1993). So a hidden pixel has no effect on any average, in either picture."""

import torch
import torch.nn.functional as F

REACH = 5  # pixels from the middle of the window to its edge
ROWS = 240  # rows of the picture per piece, to save memory


def bell(like, sigma=1.5):
    t = torch.arange(-REACH, REACH + 1, dtype=like.dtype, device=like.device)
    g = torch.exp(-0.5 * (t / sigma) ** 2)
    return g / g.sum()


def blur(x, g):
    """Blur of (C, H, W). The left and right edges of a panorama touch. Rows above and below count as zero. It is its own transpose."""
    y = F.pad(x[:, None], (REACH, REACH, 0, 0), mode="circular")
    return F.conv2d(F.conv2d(y, g.view(1, 1, 1, -1)), g.view(1, 1, -1, 1), padding=(REACH, 0))[:, 0]


def ssim(x, y, mask, k1=0.01, k2=0.03, w=None):
    """SSIM of every pixel and colour, (3, H, W). x, y: (3, H, W), 0 to 1. mask: (H, W), False hides. Hidden pixels get 1.
    With weights w: also the gradient for x of the sum of w * SSIM."""
    g, c1, c2 = bell(x), k1**2, k2**2
    x, y = torch.where(mask, x, 0), torch.where(mask, y, 0)
    share = blur(mask[None].to(x.dtype), g).clamp_min(1e-8)
    mx, my, xx, yy, xy = (blur(torch.cat((x, y, x * x, y * y, x * y)), g) / share).chunk(5)
    a1, a2 = 2 * mx * my + c1, 2 * (xy - mx * my) + c2
    b1, b2 = mx * mx + my * my + c1, xx - mx * mx + yy - my * my + c2
    b = b1 * b2
    s = a1 * a2 / b
    out = torch.where(mask, s, 1)
    if w is None:
        return out
    w = torch.where(mask, w, 0) / share
    by_mean = w * 2 * (my * (a2 - a1) / b - s * mx * (1 / b1 - 1 / b2))
    by_mean, by_xx, by_xy = blur(torch.cat((by_mean, -w * s / b2, w * 2 * a1 / b)), g).chunk(3)
    return out, torch.where(mask, by_mean + 2 * x * by_xx + y * by_xy, 0)


def loss_and_gradient(x, y, mask, w):
    """Sum of w * (1 - SSIM), averaged over the colours, and its gradient for x. x, y: (H, W, 3). In pieces: the result is that of the whole picture."""
    H = len(x)
    total, gradient = x.new_zeros(()), torch.zeros_like(x)
    for a in range(0, H, ROWS):
        b = min(H, a + ROWS)
        s = slice(max(0, a - REACH), min(H, b + REACH))
        weight = torch.zeros_like(w[s])
        weight[a - s.start : b - s.start] = w[a:b] / 3
        value, g = ssim(x[s].permute(2, 0, 1), y[s].permute(2, 0, 1), mask[s], w=weight)
        gradient[s] -= g.permute(1, 2, 0)
        total += (weight * (1 - value)).sum()
    return total, gradient


class Structure(torch.autograd.Function):
    """loss_and_gradient as one step of autograd, which keeps only the gradient in memory."""

    @staticmethod
    def forward(ctx, x, y, mask, w):
        total, ctx.gradient = loss_and_gradient(x.detach(), y, mask, w)
        return total

    @staticmethod
    def backward(ctx, g):
        return g * ctx.gradient, None, None, None


def structure_loss(x, y, mask, w):
    return Structure.apply(x, y, mask, w)
