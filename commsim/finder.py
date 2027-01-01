"""Finds the cable in a camera picture and returns it as an ordered outline.

For every pixel the network gives: is this cable, how far along the visible cable is it (0 at the commutator,
1 at the animal), and how wide is the cable here. Ordering pixels by that position keeps loops and crossings apart.

python -m commsim.finder models/finder.pt data/pic_a
"""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
from torch import nn
import torch.nn.functional as F
from .outline import N
from .picture_data import SIZE

OUT = SIZE // 2                             # the answer is given at half resolution


def arc(nodes):
    """Position 0..1 of each node along the part of the cable inside the picture, as the twist reader defines it."""
    inside = nodes[:, 2] > 0; s = np.zeros(len(nodes)); d = np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1) * (inside[1:] & inside[:-1]); s[1:] = np.cumsum(d)
    return s / max(s[-1], 1e-6), inside


def target(nodes):
    """Mask, position and width maps at half resolution."""
    s, inside = arc(nodes); m = np.zeros((OUT, OUT), np.float32); a = np.zeros_like(m); w = np.zeros_like(m); p = nodes[:, :2] / 2
    for i in range(len(nodes) - 1):
        if not (inside[i] and inside[i + 1] and nodes[i, 3] and nodes[i + 1, 3]): continue
        k = max(1, int(np.ceil(np.linalg.norm(p[i + 1] - p[i]) / 4))); wd = (nodes[i, 2] + nodes[i + 1, 2]) / 2; th = max(2, int(round(wd / 2)))
        for j in range(k):
            x, y = p[i] + (p[i + 1] - p[i]) * j / k, p[i] + (p[i + 1] - p[i]) * (j + 1) / k; x, y = tuple(int(v * 8) for v in x), tuple(int(v * 8) for v in y)
            cv2.line(m, x, y, 1.0, th, cv2.LINE_8, 3); cv2.line(a, x, y, float(s[i] + (s[i + 1] - s[i]) * (j + .5) / k), th, cv2.LINE_8, 3); cv2.line(w, x, y, float(wd), th, cv2.LINE_8, 3)
    return m, a, w


class Pictures:
    def __init__(self, path):
        z = np.load(path + ".npz"); self.jpg, self.at, self.nodes, self.ep, self.wall, self.round = (z[k] for k in ("jpg", "at", "nodes", "ep", "wall", "round"))

    def get(self, i):
        return cv2.imdecode(self.jpg[self.at[i]:self.at[i + 1]], 1)[..., ::-1].copy()


def clutter(im, rng):
    """What a real room adds: something behind the empty parts, stray cables, and shapes lying about."""
    h, w = im.shape[:2]
    if rng.random() < .8:
        k = int(rng.integers(3, 40)); bg = cv2.resize(rng.integers(0, 256, (k, k, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32); bg = bg * rng.uniform(.1, 1) + rng.uniform(0, 120) * (1 - rng.uniform(.1, 1))
        dark = cv2.erode((im.max(2) < 3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; im[dark] = bg.clip(0, 255)[dark].astype(np.uint8)
    return im


def stray(im, keep, rng):
    """Lines that are not the cable, drawn behind it."""
    o = im.copy()
    for _ in range(rng.integers(0, 4)):
        p = rng.uniform(-50, SIZE + 50, 2); d = rng.uniform(0, 6.28); q = [p]
        for _ in range(int(rng.integers(4, 30))): d += rng.normal(0, .25); p = p + 25 * np.array([np.cos(d), np.sin(d)]); q.append(p)
        cv2.polylines(o, [np.int32(q)], False, tuple(int(v) for v in rng.integers(0, 256, 3)), int(rng.integers(1, 6)), cv2.LINE_AA)
    im[~keep] = o[~keep]; return im


def sample(D, i, seed, aug):
    rng = np.random.default_rng(seed); im = D.get(i); nd = D.nodes[i].copy()
    if aug:
        im = clutter(im, rng)
        keep = np.zeros((SIZE, SIZE), np.uint8)
        for a, b in zip(nd[:-1], nd[1:]):
            if a[2] > 0 and b[2] > 0: cv2.line(keep, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, int(max(a[2], b[2])) + 3)
        im = stray(im, keep > 0, rng)
        k = float(np.exp(rng.uniform(-.35, .5))); t = rng.uniform(-3.14, 3.14) if not D.wall[i] else rng.uniform(-.25, .25); c = SIZE / 2; ca, sa = np.cos(t) * k, np.sin(t) * k
        A = np.array([[ca, -sa, c - ca * c + sa * c + rng.uniform(-60, 60)], [sa, ca, c - sa * c - ca * c + rng.uniform(-60, 60)]])
        im = cv2.warpAffine(im, A, (SIZE, SIZE), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); nd[:, :2] = np.clip(nd[:, :2], -1e5, 1e5) @ A[:, :2].T + A[:, 2]; nd[:, 2] *= k
        if rng.random() < .5: im = im[:, ::-1].copy(); nd[:, 0] = SIZE - nd[:, 0]
        nd[~((nd[:, :2] > 0).all(1) & (nd[:, :2] < SIZE).all(1)), 2] = 0
    return im, np.stack(target(nd)).astype(np.float32), nd


def spoil(x):
    """Exposure, colour, darkness, noise and blur as in real recordings. x (B, 3, H, W) in 0..1."""
    B, d = len(x), x.device; u = lambda *s: torch.rand(B, *s, device=d); k = u(1, 1, 1)
    gain = torch.where(k < .3, 1.3 + 1.7 * u(1, 1, 1), torch.where(k > .7, .1 + .5 * u(1, 1, 1), .8 + .4 * u(1, 1, 1))); x = x * gain * (.85 + .3 * u(3, 1, 1)); v = .4 * u(1, 1, 1) * (u(1, 1, 1) < .4); x = v + (1 - v) * x
    b = u(1, 1, 1) * (u(1, 1, 1) < .5); x = x * (1 - b) + F.avg_pool2d(x, 3, 1, 1) * b; g = (u(1, 1, 1) < .3).float(); x = x * (1 - g) + x.mean(1, keepdim=True) * g
    return (x + torch.randn_like(x) * .08 * u(1, 1, 1) ** 2).clamp(0, 1)


class Finder(nn.Module):
    def __init__(self, w=24):
        super().__init__(); k = [w, w * 2, w * 3, w * 4, w * 6, w * 8, w * 8]
        c = lambda a, b, s=1: nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))
        self.stem = nn.Sequential(nn.Conv2d(5, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(True)); self.down = nn.ModuleList(c(k[i], k[i + 1], 2) for i in range(6))
        self.mid = nn.TransformerEncoder(nn.TransformerEncoderLayer(k[-1], 6, 2 * k[-1], 0.0, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.up = nn.ModuleList(c(k[i + 1] + k[i], k[i]) for i in reversed(range(6))); self.out = nn.Conv2d(w, 3, 1)

    def forward(self, x):
        B, _, H, W = x.shape; y, z = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device), torch.linspace(-1, 1, W, device=x.device), indexing="ij")
        x = self.stem(torch.cat([x * 2 - 1, y.expand(B, 1, H, W), z.expand(B, 1, H, W)], 1)); s = []
        for d in self.down: s.append(x); x = d(x)
        h, w = x.shape[2:]; x = self.mid(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, -1, h, w)
        for u in self.up: k = s.pop(); x = u(torch.cat([F.interpolate(x, size=k.shape[2:], mode="nearest"), k], 1))
        return self.out(x)                     # mask logit, position, log width


def outline(o, keep=.5):
    """Network output (3, h, w) -> N points: pixel x, y in the 640 picture, width in pixels, found (0/1)."""
    p = torch.sigmoid(o[0]); ok = p > keep; r = o.new_zeros(N, 4)
    if ok.sum() < 8: return r
    v, u = torch.nonzero(ok, as_tuple=True); s = o[1][ok].clamp(0, 1) * (N - 1); w = o[2][ok].exp(); q = p[ok]
    d = (s[:, None] - torch.arange(N, device=o.device)).abs(); k = torch.exp(-.5 * (d / .5) ** 2) * (d < 1.5) * q[:, None]; m = k.sum(0); c = lambda x: (k * x[:, None]).sum(0) / m.clamp(min=1e-6)
    r[:, 0], r[:, 1], r[:, 2], r[:, 3] = c(u * 2.), c(v * 2.), c(w), (m > 1).float(); return r


def truth(nd):
    """Reference outline at the same N positions."""
    s, inside = arc(nd); i = np.nonzero(inside)[0]
    if len(i) < 2: return np.zeros((N, 4), np.float32)
    x = np.linspace(0, 1, N); g = lambda v: np.interp(x, s[i], v[i]); return np.stack([g(nd[:, 0]), g(nd[:, 1]), g(nd[:, 2]), g(nd[:, 3].astype(float)) > .5], 1).astype(np.float32)


@torch.no_grad()
def check(net, D, idx, bad=False, dev="cuda"):
    """How often the cable is found, and how far off the outline is (pixels of a 640 picture)."""
    net.eval(); E, seen, found, false = [], 0, 0, 0; torch.manual_seed(0)
    for j in np.array_split(idx, max(1, len(idx) // 16)):
        S = [sample(D, i, int(i), bad) for i in j]; x = torch.from_numpy(np.stack([s[0] for s in S])).to(dev).permute(0, 3, 1, 2).float() / 255; x = spoil(x) if bad else x
        with torch.autocast(dev): o = net(x)
        for k, s in zip(o.float(), S):
            r, t = outline(k).cpu().numpy(), truth(s[2]); a, b = r[:, 3] > 0, t[:, 3] > 0; seen += b.sum(); found += (a & b).sum(); false += (a & ~b).sum(); E.append(np.linalg.norm(r[a & b, :2] - t[a & b, :2], axis=1))
    E = np.concatenate(E); return f"found {found/max(seen,1):.3f} false {false/max(found+false,1):.3f} | error px median {np.median(E):.2f} 90% {np.quantile(E,.9):.1f} over 15 px {np.mean(E>15):.3f}"


def train(path, out, steps=12000, batch=20, dev="cuda", tests=("data/pic_round3", "data/pic_ribbon20")):
    D = Pictures(path); val = np.isin(D.ep, np.unique(D.ep)[::15]); tr, va = np.nonzero(~val)[0], np.nonzero(val)[0]; va = va[:: max(1, len(va) // 300)]; rng = np.random.default_rng(0)
    torch.manual_seed(0); net = Finder().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1); sc = torch.amp.GradScaler(dev)
    def make(k): return [sample(D, i, int(s), True)[:2] for i, s in k]
    t0 = time.time(); tot = 0.0; q = []; print(f"{len(tr)} pictures, {len(np.unique(D.ep[tr]))} rigs", flush=True)
    with ThreadPoolExecutor(6) as ex:
        for s in range(1, steps + 1):
            while len(q) < 10: q.append(ex.submit(make, list(zip(rng.choice(tr, batch), rng.integers(1 << 31, size=batch)))))
            b = q.pop(0).result(); x = torch.from_numpy(np.stack([v[0] for v in b])).to(dev).permute(0, 3, 1, 2).float() / 255; m, a, w = torch.from_numpy(np.stack([v[1] for v in b])).to(dev).unbind(1)
            net.train()
            with torch.autocast(dev): o = net(spoil(x))
            o = o.float(); p = torch.sigmoid(o[:, 0]); n = m.sum().clamp(min=1); dice = 1 - (2 * (p * m).sum((1, 2)) + 1) / (p.sum((1, 2)) + m.sum((1, 2)) + 1)
            bce = F.binary_cross_entropy_with_logits(o[:, 0], m, pos_weight=torch.tensor(3., device=dev)); pos = ((o[:, 1] - a).abs() * m).sum() / n; wid = ((o[:, 2] - w.clamp(min=.2).log()).abs() * m).sum() / n
            loss = dice.mean() + 2 * bce + 5 * pos + .3 * wid; opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); sch.step(); tot += loss.item()
            if s % (steps // 6) == 0: print(f"  step {s} loss {tot/(steps//6):.3f} {time.time()-t0:.0f}s new rigs {check(net, D, va)}", flush=True); tot = 0.0; torch.save({"state": net.state_dict(), "kind": "finder"}, out)
    return net


def load(path, dev="cuda"):
    z = torch.load(path, map_location=dev, weights_only=True); net = Finder().to(dev); net.load_state_dict(z["state"]); return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("data", nargs="?"); ap.add_argument("--steps", type=int, default=12000); a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); net = train(a.data, a.out, a.steps) if a.data else load(a.out)
    for t in ("data/pic_round3", "data/pic_ribbon20"):
        D = Pictures(t); i = np.arange(len(D.ep))
        for tag, sel in (("top", ~D.wall), ("wall", D.wall)): print(os.path.basename(t), tag, "clean:", check(net, D, i[sel]), "\n" + " " * 20 + "spoiled:", check(net, D, i[sel], True), flush=True)
