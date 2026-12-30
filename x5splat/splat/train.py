"""Train the splats. Goes on from the last saved state after a stop.

The photos are drawn as whole panoramas, four per step. A small card draws them one or two at a time and adds up the gradients, which gives the same step.
With two lens centres each photo is drawn from both lenses, each with the other lens's half switched off.
Usage: python -m x5splat.splat.train SCENE WORK OUT"""

import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize, softplus

from .. import settings
from ..gpu import card
from . import lenses
from .appearance import NF, Appearance, average, parts, picture
from .render import draw, growth_signal
from .structure import structure_loss

BATCH = 4
ROUND = 1000  # splats are split once in this many steps
CLEARLY = 0.05  # dB. An earlier state is used only if it is better by more: fine detail still improves when this score is flat
SMALLEST = 0.003  # radians; smaller splats are not split
Y0, Y1 = 0.2820947918, 0.4886025119
AHEAD, PIECE, ROWS = 32768, 65536, 50000  # splats per piece: network forward, network backward, optimiser
KEYS = ("means", "quats", "scales", "opacities", "sh0", "shN")


def nearest(x, shape):
    i, j = [(torch.arange(o, device=x.device) * n) // o for n, o in zip(x.shape[-2:], shape)]
    return x[..., i[:, None], j[None]]


class Photos:
    """Batches of photos, prepared by a second thread. The JPEG files stay in main memory and are decoded on the card."""

    def __init__(self, files, masks, depths, width, order, ahead):
        self.files, self.masks, self.depths = [torch.from_numpy(np.fromfile(f, np.uint8)) for f in files], masks, depths
        self.shape, self.order = (width // 2, width), order
        self.q, self.stop, self.stream = queue.Queue(maxsize=ahead), False, torch.cuda.Stream()
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def work(self):
        from torchvision.io import decode_jpeg

        try:
            with torch.cuda.stream(self.stream):
                for slots in self.order:
                    if self.stop:
                        return
                    x = decode_jpeg([self.files[k] for k in slots], mode="RGB", device="cuda")
                    f = x[0].shape[-1] // self.shape[1]
                    c = torch.stack([y if f == 1 else torch.nn.functional.avg_pool2d(y[None].float(), f)[0].round_().byte() for y in x])
                    c = c.permute(0, 2, 3, 1).contiguous()
                    del x
                    k = torch.as_tensor(slots)
                    m = nearest(self.masks[k].cuda(), self.shape)
                    d = nearest(self.depths[k].cuda(), self.shape)
                    t = torch.nn.functional.max_pool2d(m[:, None].float(), 16)[:, 0] > 0
                    e = torch.cuda.Event()
                    e.record()
                    self.q.put((slots, (c, m, d, t), e))
        except BaseException as x:
            self.q.put(x)

    def __iter__(self):
        while True:
            item = self.q.get()
            if isinstance(item, BaseException):
                raise item
            slots, tensors, event = item
            now = torch.cuda.current_stream()
            now.wait_event(event)
            for t in tensors:
                t.record_stream(now)
            yield (slots, *tensors)

    def close(self):
        self.stop = True
        while self.thread.is_alive():
            try:
                self.q.get(timeout=0.2)
            except queue.Empty:
                pass


class Term(torch.autograd.Function):
    """Adds the photos' own colour in place and keeps the gradient for OwnColour.backward."""

    @staticmethod
    def forward(ctx, rgb, own):
        ctx.own = own
        own.add_to(rgb)
        ctx.mark_dirty(rgb)
        return rgb

    @staticmethod
    def backward(ctx, g):
        ctx.own.g = g
        return g, None


class OwnColour:
    """The network of Appearance, written out so that it runs in pieces without autograd. It changes the constant and first-order colour of each splat."""

    def __init__(self, x, f, app, photos, C, degree):
        self.x, self.f, self.app, self.photos, self.C, self.degree = x, f, app, photos, C, degree
        self.w = [p.detach() for l in (app.net[0], app.net[2], app.net[4]) for p in (l.weight, l.bias)]
        self.e = app.e.detach()[photos]

    @torch.no_grad()
    def add_to(self, rgb):
        W1, b1, W2, b2, W3, b3 = self.w
        k = self.f.shape[1]
        n, b = len(self.x), len(self.photos)
        c, rgb, C = self.e @ W1[:, k:].T + b1, rgb.view(b, n, 3), self.C[:, None]
        for a in range(0, n, AHEAD):
            z = slice(a, min(n, a + AHEAD))
            h = ((self.f[z] @ W1[:, :k].T)[None] + c[:, None]).relu_().view(-1, 128)
            h = torch.addmm(b2, h, W2.T).relu_()
            d = torch.addmm(b3, h, W3.T).view(b, z.stop - a, 12)
            t = d[..., :3] * Y0
            if self.degree:
                q = normalize(self.x[z][None] - C, dim=-1, eps=1e-10).mul_(0.5 * Y1)
                t.addcmul_(q[..., 2:], d[..., 6:9]).addcmul_(q[..., 1:2], d[..., 3:6], value=-1).addcmul_(q[..., :1], d[..., 9:], value=-1)
            rgb[:, z] += t

    @torch.no_grad()
    def backward(self, gx):
        """Adds to gx (positions), returns the gradient of the splats' features, leaves the network's gradients on it."""
        W1, b1, W2, b2, W3, b3 = self.w
        n, m = len(self.x), self.f.shape[1]
        gf, G, ge, g = torch.zeros_like(self.f), [torch.zeros_like(w) for w in self.w], torch.zeros_like(self.e), self.g
        self.g = None
        ones, k = g.new_ones(PIECE), 0.5 * Y1
        for i in range(len(self.photos)):
            for q in torch.nonzero((g[i * n : (i + 1) * n] != 0).any(1))[:, 0].split(PIECE):
                r, o = g[i * n : (i + 1) * n][q], ones[: len(q)]
                z = torch.cat((self.f[q], self.e[i].expand(len(q), -1)), 1)
                h1 = torch.addmm(b1, z, W1.T).relu_()
                h2 = torch.addmm(b2, h1, W2.T).relu_()
                if self.degree:
                    d = torch.addmm(b3, h2, W3.T)
                    u = self.x[q] - self.C[i]
                    inv = u.norm(dim=1, keepdim=True).clamp_min_(1e-10).reciprocal_()
                    u *= inv
                    v = torch.stack((-(r * d[:, 9:]).sum(1), -(r * d[:, 3:6]).sum(1), (r * d[:, 6:9]).sum(1)), 1).mul_(k)
                    gx.index_add_(0, q, (v - u * (u * v).sum(1, keepdim=True)).mul_(inv))
                    r = torch.cat((r * Y0, r * (-k * u[:, 1:2]), r * (k * u[:, 2:]), r * (-k * u[:, :1])), 1)
                else:
                    r = torch.cat((r * Y0, r.new_zeros(len(r), 9)), 1)
                G[4].addmm_(r.T, h2)
                G[5].addmv_(r.T, o)
                r = (r @ W3).mul_(h2 > 0)
                G[2].addmm_(r.T, h1)
                G[3].addmv_(r.T, o)
                r = (r @ W2).mul_(h1 > 0)
                G[0].addmm_(r.T, z)
                G[1].addmv_(r.T, o)
                r = r @ W1
                gf.index_add_(0, q, r[:, :m])
                ge[i] += r[:, m:].sum(0)
        for p, v in zip([p for l in (self.app.net[0], self.app.net[2], self.app.net[4]) for p in (l.weight, l.bias)], G):
            p.grad = v if p.grad is None else p.grad + v
        if self.app.e.grad is None:
            self.app.e.grad = torch.zeros_like(self.app.e)
        self.app.e.grad.index_add_(0, torch.as_tensor(self.photos, device=ge.device), ge)
        return gf


def gradients(x, app, batch, photos, poses, area, degree, collect, on, at_once, pair=None):
    """Gradients of one step, loss, and the growth signal. Drawing in parts changes only rounding."""
    _, color, mask, depth, tiles = batch
    W, B, n = color.shape[2], len(photos), len(x)
    w = mask * area
    norm = w.sum().clamp_min(1)
    p = {k: v.detach().contiguous().requires_grad_() for k, v in parts(x).items()}
    total, growth, gf = torch.zeros((), device=x.device), None, torch.zeros_like(x[:, 59:])
    for a in range(0, B, at_once):
        z = slice(a, a + at_once)
        some = photos[z]
        P = poses[torch.as_tensor(some, device=x.device)]
        who, seen = some, tiles[z]
        if pair:
            (P, seen), who = pair.views(P, mask[z]), [i for i in some for _ in range(2)]
        own = OwnColour(p["means"].detach(), x[:, 59:].contiguous(), app, who, P[:, :3, 3], degree) if on.colour_per_photo else None
        c, al, info = draw(p, P, W, degree, seen, collect, (lambda rgb: Term.apply(rgb, own)) if own else None)
        if pair:
            c, al = pair.join(c), pair.join(al)
        al = al[..., 0]
        if own:
            sky = torch.stack([app.sky(i, poses[i, :3, :3], W // 2, W) for i in some])
        else:
            sky = torch.stack([app.paint(app.skyc, poses[i, :3, :3], W // 2, W) for i in some])
        rgb = c[..., :3] + (1 - al[..., None]) * sky
        real = color[z].float() / 255
        loss = ((rgb - real).abs().mean(-1) * w[z]).sum() / norm
        if on.structure_loss:
            unlike = sum(structure_loss(rgb[i], real[i], mask[z][i], w[z][i]) for i in range(len(some))) / norm
            loss = (1 - on.structure_loss) * loss + on.structure_loss * unlike
        if on.depth_loss:
            o, d = al.detach(), depth[z].float()
            dw = ((d > 0) & (o >= 0.3) & mask[z]) * area * o
            r = ((c[..., 3] / al.clamp_min(1e-4)).clamp_min(1e-4).log() - d.clamp_min(1e-4).log()).abs().clamp_max(1)
            loss = loss + (0.03 / B * (dw * r).sum((1, 2)) / dw.sum((1, 2)).clamp_min(1)).sum()
            del o, d, dw, r
        loss.backward()
        total += loss.detach()
        del c, al, rgb, sky, loss, real
        if own:
            gf += own.backward(p["means"].grad)
        if collect:
            q = growth_signal(info, bool(pair))
            growth = q if growth is None else (growth[0] + q[0], growth[1] + q[1], torch.maximum(growth[2], q[2]))
        del info
    return [p[k].grad.reshape(n, -1) for k in KEYS] + [gf], total, growth


@torch.no_grad()
def adam(x, m, v, age, grads, rate):
    age += 1
    c1, c2 = 1 - 0.9**age, 1 - 0.999**age
    for k in range(0, len(x), ROWS):
        s = slice(k, k + ROWS)
        g = torch.cat([q[s] for q in grads], 1)
        a, b = m[s].lerp_(g, 0.1), v[s].mul_(0.999).addcmul_(g, g, value=0.001)
        x[s] -= (a / c1[s]).mul_(rate).div_((b / c2[s]).sqrt_().add_(1e-8))


@torch.no_grad()
def split(x, m, v, age, pick):
    """Replace each picked splat by two along its longest axis. Together they are as opaque as before."""
    P = x[pick]
    q, sc = normalize(P[:, 3:7], dim=-1), P[:, 7:10]
    ax = sc.argmax(1, keepdim=True)
    e = torch.zeros_like(sc).scatter_(1, ax, 1)
    cr = torch.linalg.cross(q[:, 1:], e)
    off = 0.5 * sc.gather(1, ax).exp() * (e + 2 * (q[:, :1] * cr + torch.linalg.cross(q[:, 1:], cr)))
    P[:, 7:10] -= e * math.log(1.6)
    P[:, 10] = torch.logit(-torch.expm1(-0.5 * softplus(P[:, 10])), eps=1e-6)
    new = P.clone()
    P[:, :3] -= off
    new[:, :3] += off
    x[pick] = P
    for t in (m, v, age):
        t[pick] = 0
    return torch.cat((x, new)), *(torch.cat((t, t.new_zeros(len(new), t.shape[1]))) for t in (m, v, age))


def photo(path, mask, W):
    im = cv2.imread(str(path))
    if im.shape[1] != W:
        im = cv2.resize(im, (W, W // 2), interpolation=cv2.INTER_AREA)
    m = cv2.resize(cv2.imread(str(mask), 0), (W, W // 2), interpolation=cv2.INTER_NEAREST) > 0
    return torch.from_numpy(im[..., ::-1].copy()).cuda().float() / 255, torch.from_numpy(m).cuda()


def area_of(H):
    return torch.cos((torch.arange(H, device="cuda") + 0.5 - H / 2) * (math.pi / H))[:, None]


@torch.no_grad()
def score(x, app, train, views, poses, names, scene, work, W=1920, ready=None, pair=None):
    """PSNR in dB on photos that were not trained on, as it is and with the best brightness per photo."""
    if ready:
        p, sky, app = ready
    else:
        y, sky = average(x, app, train)
        p = parts(y)
    out = []
    for i in views:
        c, _ = picture(p, sky, app, poses[i], W, pair)
        ref, k = photo(work / "wide" / names[i], scene / "masks" / f"{names[i]}.png", W)
        w = (k * area_of(W // 2))[..., None]
        g = (c * ref * w).sum((0, 1)) / (c * c * w).sum((0, 1)).clamp_min(1e-9)
        out.append([float((w * (c * q - ref).square()).sum() / 3 / w.sum()) for q in (1, g)])
    return -10 * np.log10(np.array(out))


def choosing(held):
    """Which kept-out photos choose the best state, at most 16, and which are left for the final score. Every second one; none chooses if there are under 8."""
    held = np.asarray(held)
    q = held[1::2] if len(held) >= 8 else held[:0]
    q = q[np.unique(np.linspace(0, len(q) - 1, min(16, len(q))).astype(int))] if len(q) else q
    return q, np.setdiff1d(held, q)


def put(d, p):
    torch.save(d, f"{p}.part")
    os.replace(f"{p}.part", p)


def run(scene, work, out):
    gib = card.start()
    scene, work, out = Path(scene), Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    on, t0 = settings.load(work), time.time()
    z = np.load(scene / "scene.npz")
    names, train, valid = z["names"].tolist(), np.flatnonzero(~z["held"]).tolist(), np.flatnonzero(z["held"])
    steps = max(on.least_steps, (len(train) * on.draws_per_photo + 2) // BATCH)
    grow = max(ROUND, (steps * 7 // 10 + 500) // ROUND * ROUND)
    final = out / "final.pt"
    if final.exists():
        return
    torch.manual_seed(on.seed)
    rng, order = np.random.default_rng(on.seed), []
    while len(order) < steps:
        q = rng.permutation(len(train))
        order += [q[k : k + BATCH].tolist() for k in range(0, len(q) - BATCH + 1, BATCH)]
    order = order[:steps]
    start = np.load(scene / "start.npz")
    cap = int(start["limit"])
    at_once = 4 if gib >= 14 else 1 if on.photo_width > 1920 else 2
    app = Appearance(len(names)).cuda()
    opt = app.optimizer(on.colour_per_photo)
    state = out / "state.pt"
    if state.exists():
        st = torch.load(state, map_location="cuda", weights_only=True)
        x, m, v, age, step, used = [st[k] for k in ("x", "m", "v", "age", "step", "used")]
        app.load_state_dict(st["app"])
        opt.load_state_dict(st["opt"])
        del st
        print("going on from step", step)
    else:
        n, step, used = len(start["means"]), 0, 0.0
        x = torch.zeros(n, 59 + NF)
        for a, k in ((0, "means"), (7, "scales"), (11, "sh0")):
            x[:, a : a + 3] = torch.from_numpy(start[k])
        x[:, 3], x[:, 10] = 1, torch.from_numpy(start["opacities"])
        x = x.cuda()
        x[:, 59:] = torch.randn(n, NF, device="cuda") * 0.1
        m, v, age = torch.zeros_like(x), torch.zeros_like(x), torch.zeros(n, 1, device="cuda")
    rate = torch.tensor([0.00016] * 3 + [0.001] * 4 + [0.005] * 3 + [0.01] + [0.0025] * 3 + [0.000125] * 45 + [0.0025] * NF, device="cuda")
    poses = torch.from_numpy(z["poses"]).cuda()
    step_to_lens = lenses.of_scene(z)
    pair = None if step_to_lens is None else lenses.Pair(step_to_lens)
    masks = torch.from_numpy(np.stack([cv2.imread(str(scene / "masks" / f"{names[i]}.png"), 0) > 0 for i in train]))
    depths = torch.from_numpy(np.stack([np.load(scene / "depth" / f"{names[i]}.npz")["radial"] for i in train]))
    loader = Photos([work / "wide" / names[i] for i in train], masks, depths, on.photo_width, order[step:], 3 if gib >= 14 else 1)
    area, few = area_of(on.photo_width // 2), choosing(valid)[0]
    judged = max(250, round(steps / 20 / 250) * 250)  # steps between two scores
    best_file, best = out / "best.pt", None
    if best_file.exists():
        best = torch.load(best_file, map_location="cpu", weights_only=True)["score"] if step else None
    print(
        f"{len(x):,} splats, limit {cap:,}, {len(train)} photos, {steps} steps, {at_once} photos drawn at once, {'two lens centres' if pair else 'one centre'} per photo",
        flush=True,
    )
    signal, t1, s1 = None, time.time(), step

    def log(**k):
        k = dict(
            step=step,
            splats=len(x),
            minutes=round((used + time.time() - t0) / 60, 1),
            gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
            **k,
        )
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(k) + "\n")
        print(json.dumps(k), flush=True)

    def keep():
        put(dict(x=x, m=m, v=v, age=age, step=step, app=app.state_dict(), opt=opt.state_dict(), used=used + time.time() - t0), state)

    for slots, *batch in loader:
        step += 1
        opt.zero_grad(set_to_none=True)
        collect = ROUND <= step + 7 and step <= grow and (-step) % ROUND < 8 and len(x) < cap
        grads, loss, growth = gradients(
            x, app, (slots, *batch), [train[k] for k in slots], poses, area, min(3, (step - 1) // 1000), collect, on, at_once, pair
        )
        del batch
        if collect:
            signal = growth if signal is None else (signal[0] + growth[0], signal[1] + growth[1], torch.maximum(signal[2], growth[2]))
        opt.step()
        adam(x, m, v, age, grads, rate)
        del grads, growth
        if signal is not None and step % ROUND == 0:
            rounds = (grow - step) // ROUND + 1
            room = round(len(x) * ((cap / len(x)) ** (1 / rounds) - 1)) if rounds > 1 else cap - len(x)
            q = signal[0] / signal[1].clamp_min(1)
            can = torch.where((signal[1] > 0) & (q > 0) & (signal[2] >= SMALLEST))[0]
            room, signal = min(room, len(can)), None
            if room > 0:
                x, m, v, age = split(x, m, v, age, can[q[can].topk(room).indices])
            del q, can
            torch.cuda.empty_cache()
        if step % 250 == 0 or step == steps:
            value = float(loss)
            if not math.isfinite(value):
                raise SystemExit("FAIL training: the loss is not a number")
            log(loss=round(value, 5), ms=round((time.time() - t1) / (step - s1) * 1000))
            t1, s1 = time.time(), step
        if len(few) and (step == steps or (step % judged == 0 and step >= steps // 2)):
            r = score(x, app, train, few, poses, names, scene, work, pair=pair)
            now = float(r[:, 1].mean())
            log(held_psnr=round(float(r[:, 0].mean()), 2), held_psnr_best_brightness=round(now, 2))
            if on.keep_best and step < steps and (best is None or now >= best):
                best = now
                put(dict(x=x, app=app.state_dict(), step=step, score=now), best_file)
            torch.cuda.empty_cache()
            t1, s1 = time.time(), step
        if step % 1000 == 0 and step < steps:
            keep()
            t1, s1 = time.time(), step
        if step >= steps:
            break
    loader.close()
    result = dict(x=x, app=app.state_dict(), step=step)
    if on.keep_best and best is not None and best > now + CLEARLY:
        q = torch.load(best_file, map_location="cuda", weights_only=True)
        result = {k: q[k] for k in ("x", "app", "step")}
        print(
            f"NOTE: the state of step {q['step']} is used. On {len(few)} kept-out photos it was {best - now:.2f} dB better than the last one"
        )
    put(result | dict(minutes=(used + time.time() - t0) / 60, gib=torch.cuda.max_memory_reserved() / 2**30), final)
    best_file.unlink(missing_ok=True)
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    run(*sys.argv[1:4])
