"""First splats of a scene: the points of the path, a few points from depth, and (switch matched_start_points) points matched between photos.

Matching
1. In each photo, sweep a scale factor over its depth map, so that the matching window follows the slant of the surface, and compare with other
   photos at several distances. The depth map gives only the shape and the search range.
2. Keep a pixel if the results of other photos put the same point there. Average them.
3. Spread the points so that each answers for the same amount of picture detail, never finer than two pixels of the third-nearest photo.
4. Where the points around a place form a sheet, move them onto it.

Usage: python -m x5splat.splat.points SCENE WORK depth|thin       `depth` goes on where it stopped.
Large arrays stay in main memory on small cards; the result does not depend on that."""

import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import settings
from ..gpu import card
from . import lenses

F = torch.nn.functional
D = "cuda"
PI = np.pi
SH0 = 0.28209479177387814
WIDTH = 1920  # of the pictures that are matched
VIEWS, SOURCES, FRIENDS = 800, 8, 12  # most photos to sweep; photos compared with each; photos that may confirm it
BASELINE = 0.04, 0.4  # distance between two photos as a share of the depth
RANGE, STEPS, WINDOW = 0.5, 72, 9
ANGLE = 1.0, 35.0  # between two rays to a point, degrees
MATCH, LEAD, TEXTURE, TEXTURE_SMALL = 0.5, 0.015, 0.02, 0.012
AGREE_PX, AGREE_DEPTH, AGREE_VIEWS = 1.5, 0.02, 3
SPACING_PX, FLOOR, SHEET = 2.0, 0.02, 0.25
SIGMA, OPACITY = 0.5, 0.1
PART = 12_000_000  # most points to sort at once
SHARE = 0.6  # of the splat limit


class Scene:
    def __init__(self, scene, work):
        self.o, self.work = Path(scene), Path(work)
        z = np.load(self.o / "scene.npz")
        self.z, self.names = z, z["names"].tolist()
        self.train = [int(i) for i in np.flatnonzero(~z["held"])]
        self.P = torch.from_numpy(z["poses"]).to(D)
        self.lens = lenses.of_scene(z, D)  # each distance counts from the lens that saw it
        self.gib = card.memory()
        self.far = "cpu" if self.gib < 14 else D  # where large arrays live
        self.room = int(min(400, max(40, (self.gib - 4) * 40)))  # matched pictures kept on the card (14 MB each)
        self.on = settings.load(work)
        self.limit = self.on.splats or card.splats_for(self.gib, len(self.names))
        self.bank = OrderedDict()
        n = np.unique(np.linspace(0, len(self.train) - 1, min(len(self.train), VIEWS)).round().astype(int))
        self.refs = [self.train[k] for k in n]
        self.at = {i: k for k, i in enumerate(self.train)}
        self.mono = torch.from_numpy(np.stack([self.depth(i) for i in self.train]).astype(np.float16)).to(D)
        self.sweeps = self.o / "sweep"

    def mask(self, i, size):
        return cv2.resize(cv2.imread(str(self.o / "masks" / f"{self.names[i]}.png"), 0), size, interpolation=cv2.INTER_NEAREST) > 0

    def depth(self, i):
        r = np.load(self.o / "depth" / f"{self.names[i]}.npz")["radial"].astype("f")
        return np.where(self.mask(i, (800, 400)) & np.isfinite(r), r, 0)

    def picture(self, i):
        """Log brightness, what is usable, and colour bytes."""
        b = self.bank
        if i not in b:
            from torchvision.io import decode_jpeg

            torch.cuda.synchronize()  # decoding while other work indexes arrays has given corrupt indices
            x = decode_jpeg(torch.from_numpy(np.fromfile(self.work / "wide" / self.names[i], np.uint8)), mode="RGB", device=D)[None].float()
            torch.cuda.synchronize()
            x = F.avg_pool2d(x, x.shape[-1] // WIDTH)
            g = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
            m = torch.from_numpy(self.mask(i, (WIDTH, WIDTH // 2))).to(D)
            b[i] = ((g + 16).log(), m[None, None].float(), x[0].round().byte())
            while len(b) > self.room:
                b.popitem(last=False)
        b.move_to_end(i)
        return b[i]


def rays(w):
    u, v = torch.meshgrid(torch.arange(w, device=D), torch.arange(w // 2, device=D), indexing="xy")
    lo, la = (u + 0.5 - w / 2) * 2 * PI / w, (v + 0.5 - w / 4) * 2 * PI / w
    return torch.stack((la.cos() * lo.sin(), la.sin(), la.cos() * lo.cos()), -1)


def grid(q):
    """Points in the camera's axes to grid_sample coordinates and distance."""
    L = q.norm(dim=-1).clamp_min(1e-9)
    return torch.stack((torch.atan2(q[..., 0], q[..., 2]) / PI, torch.asin((q[..., 1] / L).clamp(-1, 1)) * 2 / PI), -1), L


def seen(p, X, lens=None):
    """Points X (world) in a photo with pose p: grid coordinates, distance, and the way from the lens to them in world axes."""
    v = X - p[:3, 3]
    if lens is not None:
        v = v - lenses.lens_of(v @ p[:3, :3], lens) @ p[:3, :3].T  # the lens on whose side the point lies
    return *grid(v @ p[:3, :3]), v


def origin(p, ray, lens=None):
    """Where the rays (camera axes) of a photo start, world axes."""
    return p[:3, 3] if lens is None else p[:3, 3] + lenses.lens_of(ray, lens) @ p[:3, :3].T


def look(a, g):
    return F.grid_sample(a, g[None] if g.ndim == 3 else g, mode="bilinear", padding_mode="border", align_corners=False)


def pixel(g, w):
    return ((g[..., 0] + 1) * w / 2).long() % w, ((g[..., 1] + 1) * w / 4).long().clamp(0, w // 2 - 1)


def box(a, n):
    return F.avg_pool2d(F.pad(F.pad(a, (n // 2, n // 2, 0, 0), mode="circular"), (0, 0, n // 2, n // 2), mode="replicate"), n, 1)


def blur(a, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=a.device) / s) ** 2).to(a.dtype)
    k = k / k.sum()
    a = F.pad(F.pad(a, (r, r, 0, 0), mode="circular"), (0, 0, r, r), mode="replicate")
    return F.conv2d(F.conv2d(a, k[None, None, None]), k[None, None, :, None])


def partners(s, i, pool, count, lo, hi):
    """Photos from the pool at spread-out distances, each the one that sees most of the same surfaces."""
    P, d = s.P, s.mono[s.at[i]][2::4, 2::4].float()
    use = d > 0
    if use.sum() < 200:
        return []
    z25, z90 = [float(torch.quantile(d[use], q)) for q in (0.25, 0.9)]
    X = (rays(200)[use] * d[use][:, None]) @ P[i, :3, :3].T + P[i, :3, 3]  # only a rough overlap: no lens needed
    X = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:1500].to(D)]
    T = torch.tensor(pool, device=D)
    b = (P[T, :3, 3] - P[i, :3, 3]).norm(dim=1)
    ok = (b > lo * z25) & (b < hi * z90) & (T != i)
    T, b = T[ok], b[ok]
    if not len(T):
        return []
    share = []
    for t in T.split(200):
        g, L = grid(torch.einsum("bij,bnj->bni", P[t, :3, :3].mT, X[None] - P[t, None, :3, 3]))
        u, v = pixel(g, 800)
        w = s.mono[torch.tensor([s.at[int(q)] for q in t], device=D)[:, None], v, u].float()
        share.append(((w > 0) & ((w / L).log().abs() < 0.15)).float().mean(1))
    share = torch.cat(share)
    bins = ((b / (lo * z25)).log() / np.log(hi * z90 / (lo * z25)) * count).long().clamp(0, count - 1)
    out = []
    for k in range(count):
        q = torch.where(bins == k)[0]
        if len(q):
            j = q[share[q].argmax()]
            out += [int(T[j])] if share[j] > 0.1 else []
    if len(out) < count:
        rest = [int(T[j]) for j in share.argsort(descending=True) if int(T[j]) not in out and share[j] > 0.1]
        out += rest[: count - len(out)]
    return out


@torch.no_grad()
def sweep(s, i, R):
    """Distance of every pixel of photo i that matches at least three other photos well. 0: none."""
    W, H, P = WIDTH, WIDTH // 2, s.P
    src = partners(s, i, s.train, SOURCES, *BASELINE)
    if len(src) < 3:
        return None
    m = s.depth(i)
    hole = (m <= 0).astype(np.uint8)
    _, lab = cv2.distanceTransformWithLabels(hole, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    f = np.zeros(lab.max() + 1, "f")
    f[lab[hole == 0]] = m[hole == 0]  # holes take the nearest known depth
    base = torch.from_numpy(cv2.resize(f[lab], (W, H), interpolation=cv2.INTER_LINEAR)).to(D)
    a, ok, _ = s.picture(i)
    n = WINDOW
    ma = box(a, n)
    va = box(a * a, n) - ma * ma
    fine = (box(a * a, 5) - box(a, 5) ** 2).clamp_min(0).sqrt()[0, 0]
    ray, c = R @ P[i, :3, :3].T, origin(P[i], R, s.lens)
    scale = torch.linspace(-RANGE, RANGE, STEPS, device=D)
    cost = torch.full((STEPS, H, W), -1.0, device=D, dtype=torch.float16)
    B = [s.picture(j) for j in src]
    lo, hi = [np.cos(np.radians(q)) for q in ANGLE]
    for k, e in enumerate(scale):
        X = ray * (base * e.exp())[..., None] + c
        r = []
        for j, (b, mb, _) in zip(src, B):
            g, L, v = seen(P[j], X, s.lens)
            cosine = (v * ray).sum(-1) / L
            t = look(torch.cat((b, mb), 1), g)
            w = t[:, :1]
            mw = box(w, n)
            vw = box(w * w, n) - mw * mw
            q = (box(a * w, n) - ma * mw) / ((va + 4e-4) * (vw + 4e-4)).sqrt()
            r.append(torch.where((t[:, 1:] > 0.99) & (cosine < lo) & (cosine > hi), q, -1)[0, 0])
        r = torch.stack(r).sort(0, descending=True).values
        count = (r > -1).sum(0)
        top = ((count + 1) // 2).clamp_min(2)  # the better half: some photos always look at something in front
        cost[k] = torch.where(count >= 3, r.cumsum(0).gather(0, (top - 1)[None])[0] / top, -1)
    for q in range(0, STEPS, 8):
        cost[q : q + 8] = blur(cost[q : q + 8, None].float(), 1.5)[:, 0].half()
    best, k = cost.max(0)
    second = torch.full_like(best, -1)
    for q in range(STEPS):
        second = torch.where((q - k).abs() > 5, torch.maximum(second, cost[q]), second)
    q = k.clamp(1, STEPS - 2)
    l, m0, h = [cost.gather(0, (q + o)[None])[0].float() for o in (-1, 0, 1)]
    off = ((l - h) / (2 * (l - 2 * m0 + h) - 1e-9)).clamp(-1, 1)
    good = (
        (ok[0, 0] > 0)
        & (best > MATCH)
        & (best - second > LEAD)
        & (k > 1)
        & (k < STEPS - 2)
        & (va[0, 0].clamp_min(0).sqrt() > TEXTURE)
        & (fine > TEXTURE_SMALL)
    )
    return torch.where(good, base * (scale[0] + (q + off) * (scale[1] - scale[0])).exp(), 0.0)


def depth(s):
    s.sweeps.mkdir(exist_ok=True)
    R = rays(WIDTH)
    todo = [i for i in s.refs if not (s.sweeps / f"{i:05d}.npy").exists()]
    t0 = time.time()
    for n, i in enumerate(todo):
        d = sweep(s, i, R)
        x = np.zeros((WIDTH // 2, WIDTH), np.float16) if d is None else d.cpu().numpy().astype(np.float16)
        np.save(s.sweeps / "part.npy", x)
        os.replace(s.sweeps / "part.npy", s.sweeps / f"{i:05d}.npy")
        if n % 25 == 0:
            print(
                f"photo {n + 1} of {len(todo)}, matched {100 * (x > 0).mean():.0f}%, {(time.time() - t0) / (n + 1):.1f} s each", flush=True
            )


@torch.no_grad()
def fuse(s):
    """Points that several photos agree on: position, colour, agreeing photos, distance."""
    W, P, K, R = WIDTH, s.P, WIDTH / (2 * PI), rays(WIDTH)
    use = s.refs
    at = {i: k for k, i in enumerate(use)}
    Z = torch.from_numpy(np.stack([np.load(s.sweeps / f"{i:05d}.npy") for i in use])).to(s.far)
    C = torch.empty((len(use), 3, W // 2, W), dtype=torch.uint8, device=s.far)
    for i in use:
        C[at[i]] = s.picture(i)[2]
        s.bank.clear()
    out, tot = [np.zeros((0, 8), "f")], np.zeros(3)
    for i in use:
        d = Z[at[i]].to(D).float()
        on = d > 0
        d = d[on]
        if len(d) < 50:
            continue
        c = origin(P[i], R[on], s.lens)
        X = (R[on] * d[:, None]) @ P[i, :3, :3].T + c
        col = C[at[i]].to(D)[:, on].T.float()
        n = torch.zeros(len(X), device=D)
        sX, sC = X.clone(), col.clone()
        for j in partners(s, i, use, FRIENDS, 0.02, 0.5):
            g, L, w = seen(P[j], X, s.lens)
            u, v = pixel(g, W)
            e = Z[at[j]].to(D)[v, u].float()
            y = (R[v, u] * e[:, None]) @ P[j, :3, :3].T + origin(P[j], R[v, u], s.lens) - c
            y = y / y.norm(dim=-1).clamp_min(1e-9)[:, None]
            angle = (y - (X - c) / d[:, None]).norm(dim=-1)
            ok = (e > 0) & ((e / L).log().abs() < AGREE_DEPTH) & (angle * K < AGREE_PX + 0.7)  # .7: rounding to a pixel
            sX += torch.where(ok[:, None], (P[j, :3, 3] if s.lens is None else X - w) + w * (e / L)[:, None], 0.0)
            sC += torch.where(ok[:, None], C[at[j]].to(D)[:, v, u].T.float(), 0.0)
            n += ok
        k = n >= AGREE_VIEWS
        tot += [on.numel(), len(k), int(k.sum())]
        out.append(torch.cat((sX[k] / (n[k, None] + 1), sC[k] / (n[k, None] + 1), n[k, None], d[k, None]), 1).cpu().numpy())
    del Z, C
    x, at = np.empty((sum(map(len, out)), 8), "f"), 0
    for k in range(len(out)):  # one after another, so that main memory never holds the points twice
        x[at : at + len(out[k])] = out[k]
        at, out[k] = at + len(out[k]), None
    print(
        f"{len(use)} photos, pixels matched {100 * tot[1] / max(1, tot[0]):.0f}%, of these confirmed {100 * tot[2] / max(1, tot[1]):.0f}%, points {len(x):,}",
        flush=True,
    )
    return x


def code(c):
    return c[:, 0] * 73856093 ^ c[:, 1] * 19349663 ^ c[:, 2] * 83492791


def cells(X, size, i=None):
    """Cell number of every point, or of the points i. A few million at a time: the steps in between need five times the memory of the result."""
    return torch.cat([code(torch.floor((x if i is None else X[x]) / size).long()) for x in (X if i is None else i).split(2_000_000)])


def first(X, r, rank, taken=None):
    """One point per cell, the lowest rank. Cell sizes are half-octave steps of the wanted spacing r, fine cells first. Points in `taken` block their cell.
    Many points are sorted in PARTs of whole cells, so that a long walk fits a small card; the points and their order do not depend on it."""
    lev, keep = (2 * torch.log2(r)).round().short(), []
    for l in sorted(lev.unique().tolist()):
        i = torch.where(lev == l)[0]
        size = 2 ** (l / 2)
        key = cells(X, size, i)
        full = [cells(X, size, k) for k in keep if len(k)] + ([cells(taken, size)] if taken is not None and len(taken) else [])
        full = torch.cat(full) if full else key[:0]
        parts, got = 1 + max(len(i), len(full)) // PART, []
        for b in range(parts):
            q, k, f = i, key, full
            if parts > 1:
                at = torch.where(key % parts == b)[0]
                q, k, f = i[at], key[at], full[full % parts == b]
                del at
            o = rank[q].argsort(stable=True)
            k, o2 = k[o].sort(stable=True)
            new = torch.ones(len(k), dtype=torch.bool, device=X.device)
            new[1:] = k[1:] != k[:-1]
            k, q = k[new], q[o[o2[new]]]
            del o, o2, new
            if len(f):
                f = f.sort().values
                new = f[torch.searchsorted(f, k).clamp_max(len(f) - 1)] != k
                k, q = k[new], q[new]
            got.append((k, q))
        del i, key, full, k, q, f
        k, q = [torch.cat(a) for a in zip(*got)]
        keep.append(q[k.argsort()] if parts > 1 else q)
        del got, k, q
    return torch.cat(keep)


def view_of(s, X, t, dets):
    """Distance of each point in photo t (1e9 if hidden) and its share of that photo's detail."""
    g, L, _ = seen(s.P[s.train[t]], X, s.lens)
    u, v = pixel(g, 800)
    w = s.mono[t][v, u].float()
    u, v = pixel(g, WIDTH // 2)
    L = torch.where((w > 0) & ((w / L).log().abs() < 0.3), L, 1e9)
    return L, torch.where(L < 1e8, L**-2 * (dets[t].to(D)[v, u].float() + FLOOR), 0.0)


@torch.no_grad()
def flatten(X, s, A, cells=8.0):
    """Move points X, wanted spacing s, onto the sheet that the points A around them form. Also: which to keep."""
    out, keep = X.clone(), torch.ones(len(X), dtype=torch.bool, device=D)
    lev = (2 * torch.log2(s)).round()
    for l in lev.unique().tolist():
        i = torch.where(lev == l)[0]
        h = cells * 2 ** (l / 2)
        g = X[i] / h
        part = g - g.floor()
        half = (part < 0.25) | (part >= 0.75)  # near the wall of a cell: use the shifted grid on that axis
        which = (half * torch.tensor([1, 2, 4], device=D)).sum(1)
        for c in which.unique().tolist():
            w = torch.tensor([c & 1, c >> 1 & 1, c >> 2 & 1], device=D) * 0.5
            j = i[which == c]
            u, inv = code(torch.floor(X[j] / h + w).long()).unique(return_inverse=True)
            n, m, q = torch.zeros(len(u), device=D), torch.zeros((len(u), 3), device=D), torch.zeros((len(u), 9), device=D)
            for a in A.split(4_000_000):
                k = code(torch.floor(a / h + w).long())
                at = torch.searchsorted(u, k).clamp_max(len(u) - 1)
                ok = u[at] == k
                at, p = at[ok], a[ok]
                p = p / h - (torch.floor(p / h + w) - w + 0.5)
                n.index_add_(0, at, torch.ones(len(at), device=D))
                m.index_add_(0, at, p)
                q.index_add_(0, at, (p[:, :, None] * p[:, None]).view(-1, 9))
            m = m / n.clamp_min(1)[:, None]
            cov = (q / n.clamp_min(1)[:, None]).view(-1, 3, 3) - m[:, :, None] * m[:, None]
            e, V = torch.linalg.eigh(cov + 1e-9 * torch.eye(3, device=D))
            flat = ((n >= 12) & (e[:, 0] < SHEET * e[:, 1]))[inv]
            x = X[j] / h - (torch.floor(X[j] / h + w) - w + 0.5)
            N = V[inv, :, 0]
            o = ((x - m[inv]) * N).sum(1)
            out[j] = torch.where(flat[:, None], X[j] - (o * h)[:, None] * N, X[j])
            keep[j] = ~flat | (o.abs() < 2 * e[inv, 0].clamp_min(1e-9).sqrt() + 0.02)
    return out, keep


def most_points(gib):
    """How many points the steps after the first thinning can hold: about 120 bytes each, next to what the depth maps and the driver take."""
    return int((gib - 1.6) * card.GIB / 120)


def thinned(x, spacing, most, blocks=16):
    """One point per cell of the wanted spacing, done in blocks of space so that all points need not be on the card at once.
    Still more than `most` left: again with a wider spacing. The splats end up much farther apart than that."""
    side = float(np.median(x[:, 7])) * 0.5
    while True:
        block = np.empty(len(x), np.uint8)
        for a in range(0, len(x), 4_000_000):
            b = np.floor(x[a : a + 4_000_000, :3] / side).astype(np.int64)
            block[a : a + len(b)] = (b[:, 0] * 73856093 ^ b[:, 1] * 19349663 ^ b[:, 2] * 83492791) % blocks
        part = []
        for b in range(blocks):
            q = x[block == b]
            if len(q):
                at = lambda c: torch.from_numpy(np.ascontiguousarray(q[:, c])).to(D)
                part.append(q[first(at(slice(3)), at(7) * spacing, -at(6)).cpu().numpy()])
        x = np.concatenate(part)
        if len(x) <= most:
            return x
        print(f"{len(x):,} points are left, more than the {most:,} that fit the card: wider spacing", flush=True)
        spacing *= 2**0.5


@torch.no_grad()
def matched(s, old, total):
    """At most `total` new points: position, spacing, colour."""
    dets = []
    for j in s.train:
        g = s.picture(j)[0]
        dets.append(F.avg_pool2d((box(g * g, WINDOW) - box(g, WINDOW) ** 2).clamp_min(0).sqrt(), 2)[0, 0].half().to(s.far))
        s.bank.clear()
    x = fuse(s)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if len(x) < 1000 or total <= 0:
        return None
    full = 2 * PI / 3840
    most = most_points(s.gib)
    if len(x) > 8_000_000 and s.gib < 14 or len(x) > most:
        x = thinned(x, full * SPACING_PX, most)
    X, n, d = [torch.from_numpy(np.ascontiguousarray(x[:, q])).to(D) for q in (slice(3), 6, 7)]
    i = first(X, d * full * SPACING_PX, -n)
    X, n, d = X[i], n[i], d[i]
    col = torch.from_numpy(x[i.cpu().numpy(), 3:6])  # colours wait in main memory
    del x, i
    near, seen = torch.full((len(X), 3), 1e9, device=D), torch.zeros(len(X), device=D)
    for t in range(len(s.train)):
        for a in torch.arange(len(X), device=D).split(4_000_000):
            L, w = view_of(s, X[a], t, dets)
            seen[a] += w
            near[a] = torch.cat((near[a], L[:, None]), 1).sort(1).values[:, :3]
    foot = torch.where(near[:, 2] < 1e8, near[:, 2], torch.maximum(d, near[:, 0].where(near[:, 0] < 1e8, d))) * full * SPACING_PX
    each = full / torch.maximum(seen, d**-2 * FLOOR).sqrt()  # spacing at which a point answers for one unit of detail
    del near, seen, d
    want = lambda k: torch.maximum(foot, each * k)

    def solve():
        pick = lambda k: first(X, want(k), -n, old)
        lo, hi = 0.05, 1000.0
        i = pick(lo)
        if len(i) <= total:
            return i, lo
        for _ in range(14):
            k = (lo * hi) ** 0.5
            lo, hi = (k, hi) if len(pick(k)) > total else (lo, k)
        return pick(hi), hi

    _, k = solve()
    c = first(X, want(k) * 0.4, -n)
    Y, ok = flatten(X[c], want(k)[c], X)
    Y, c = Y[ok], c[ok]
    for side in (8.0, 5.0):
        Y2, ok = flatten(Y, want(k)[c], Y, side)
        close = (Y2 - X[c]).norm(dim=1) < 3 * want(k)[c]
        Y, c = torch.where(close[:, None], Y2, Y)[ok], c[ok]
    X, n, col, foot, each = Y, n[c], col[c.cpu()].to(D), foot[c], each[c]
    i, k = solve()
    print(f"matched points {len(i):,}, spacing factor {k:.2f}", flush=True)
    return X[i].cpu().numpy(), want(k)[i].cpu().numpy(), col[i].cpu().numpy()


def seeds(s, limit=150000):
    """A few points straight from depth, where the photos before and after agree. They cover what has no path points."""
    h, w = 400, 800
    v, u = np.mgrid[3:h:6, 3:w:6]
    lo, la = (u + 0.5 - w / 2) * (2 * PI / w), (v + 0.5 - h / 2) * (2 * PI / w)
    ray = np.stack((np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)), -1)
    P, tr = s.z["poses"].astype(float), s.train
    lens = None if s.lens is None else s.z["lens_step"].astype(float)
    out = [np.zeros((0, 7))]
    for o in range(1, len(tr) - 1, 4):
        i = tr[o]
        d = s.depth(i)[v, u]
        use = d > 0
        if not use.any():
            continue
        X = (ray[use] * d[use, None]) @ P[i, :3, :3].T + origin(P[i], ray[use], lens)
        ok = np.ones(len(X), bool)
        for j in (tr[o - 1], tr[o + 1]):
            q = (X - P[j, :3, 3]) @ P[j, :3, :3]
            q = q if lens is None else q - lenses.lens_of(q, lens)
            r = np.linalg.norm(q, axis=1)
            x = np.floor(w / 2 + np.arctan2(q[:, 0], q[:, 2]) * w / (2 * PI)).astype(int) % w
            y = np.floor(h / 2 + np.arcsin((q[:, 1] / r.clip(1e-8)).clip(-1, 1)) * w / (2 * PI)).astype(int).clip(0, h - 1)
            e = s.depth(j)[y, x]
            ok &= (e > 0) & (abs(e - r) <= 0.08 * r)
        im = cv2.resize(cv2.imread(str(s.work / "f4" / s.names[i])), (w, h), interpolation=cv2.INTER_AREA)[..., ::-1]
        out.append(np.column_stack((X[ok], im[v[use][ok], u[use][ok]], d[use][ok] * (2 * PI / w) * 2)))
    x = np.concatenate(out)
    return x if len(x) <= limit else x[np.random.default_rng(42).choice(len(x), limit, replace=False)]


def thin(s):
    z = s.z
    parts = [(z["means"], z["sizes"], z["rgb"], OPACITY)]
    x = seeds(s)
    parts.append((x[:, :3], x[:, 6].clip(1e-6), x[:, 3:6], 0.05))
    old = np.concatenate([p[0] for p in parts]).astype("f")
    if len(old) > 0.9 * s.limit:  # a small limit: keep room to split
        q = np.random.default_rng(42).random(len(old)) < 0.9 * s.limit / len(old)
        cut = np.split(q, [len(z["means"])])
        parts = [tuple(a[k] if isinstance(a, np.ndarray) else a for a in p) for p, k in zip(parts, cut)]
        old = old[q]
    made = None
    if s.on.matched_start_points:
        made = matched(s, torch.from_numpy(old).to(D), int(min(SHARE * s.limit, 0.95 * s.limit - len(old))))
        if made is None:
            print("WARNING: almost nothing could be matched between photos. The splat starts from the points of the path and of depth")
        else:
            parts.append((made[0], made[1] * SIGMA, made[2], OPACITY))
    cat = lambda f: np.concatenate([f(*p) for p in parts]).astype("f")
    np.savez(
        s.o / "part.npz",
        means=cat(lambda x, r, c, a: x),
        scales=cat(lambda x, r, c, a: np.repeat(np.log(r)[:, None], 3, 1)),
        opacities=cat(lambda x, r, c, a: np.full(len(x), np.log(a / (1 - a)))),
        sh0=cat(lambda x, r, c, a: (c / 255 - 0.5) / SH0),
        limit=s.limit,
    )
    os.replace(s.o / "part.npz", s.o / "start.npz")
    print(
        json.dumps(
            {"path": len(parts[0][0]), "depth": len(parts[1][0]), "matched": 0 if made is None else len(made[0]), "splat limit": s.limit}
        )
    )


def main(scene, work, what):
    card.start()
    cv2.setNumThreads(1)
    s = Scene(scene, work)
    dict(depth=depth, thin=thin)[what](s)
    print("memory GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
