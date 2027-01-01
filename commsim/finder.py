"""Finds the cable in a camera picture and returns it as an ordered outline.

Besides the picture, the network gets the region the cable can reach and where its two ends are (see reach.py).
For every pixel it gives: is this cable, which way does the cable run here (towards the animal), how far along is it,
and how wide. The outline is then followed step by step from the animal, which keeps loops and crossings apart.

python -m commsim.finder models/finder.pt data/pic_b --exclude-held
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
from .reach import reachable, project, floor, hints

OUT = SIZE // 2                             # the answer is given at half resolution


def arc(nodes):
    """Position 0..1 of each node along the part of the cable inside the picture, as the twist reader defines it."""
    inside = nodes[:, 2] > 0; s = np.zeros(len(nodes)); d = np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1) * (inside[1:] & inside[:-1]); s[1:] = np.cumsum(d)
    return s / max(s[-1], 1e-6), inside


def target(nodes):
    """Mask, position, width and direction (x, y; towards the animal) at half resolution."""
    s, inside = arc(nodes); m = np.zeros((OUT, OUT), np.float32); a = np.zeros_like(m); w = np.zeros_like(m); dx = np.zeros_like(m); dy = np.zeros_like(m); p = nodes[:, :2] / 2
    for i in range(len(nodes) - 1):
        if not (inside[i] and inside[i + 1] and nodes[i, 3] and nodes[i + 1, 3]): continue
        k = max(1, int(np.ceil(np.linalg.norm(p[i + 1] - p[i]) / 4))); wd = (nodes[i, 2] + nodes[i + 1, 2]) / 2; th = max(2, int(round(wd / 2))); v = p[i + 1] - p[i]; v = v / max(np.linalg.norm(v), 1e-6)
        for j in range(k):
            x, y = p[i] + (p[i + 1] - p[i]) * j / k, p[i] + (p[i + 1] - p[i]) * (j + 1) / k; x, y = tuple(int(v * 8) for v in x), tuple(int(v * 8) for v in y)
            cv2.line(m, x, y, 1.0, th, cv2.LINE_8, 3); cv2.line(a, x, y, float(s[i] + (s[i + 1] - s[i]) * (j + .5) / k), th, cv2.LINE_8, 3); cv2.line(w, x, y, float(wd), th, cv2.LINE_8, 3); cv2.line(dx, x, y, float(v[0]), th, cv2.LINE_8, 3); cv2.line(dy, x, y, float(v[1]), th, cv2.LINE_8, 3)
    return m, a, w, dx, dy


class Pictures:
    def __init__(self, path):
        z = np.load(path + ".npz"); self.jpg, self.at, self.nodes, self.ep, self.wall, self.round = (z[k] for k in ("jpg", "at", "nodes", "ep", "wall", "round")); self.cam, self.rig, self.held = z["cam"], z["rig"], z["held"]

    def get(self, i):
        return cv2.imdecode(self.jpg[self.at[i]:self.at[i + 1]], 1)[..., ::-1].copy()


def clutter(im, keep, rng):
    """What a real room adds behind the arena: uneven light, furniture, equipment, edges and texture."""
    h, w = im.shape[:2]; col = lambda: rng.uniform(0, 255) * np.ones(3) + rng.normal(0, 15, 3)
    if rng.random() < .1: return im
    k = int(rng.integers(3, 40)); bg = cv2.resize(rng.integers(0, 256, (k, k, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32); bg = bg * rng.uniform(.05, .6) + col().astype(np.float32) * rng.uniform(.3, 1); grey = rng.uniform(.3, 1); bg = bg * (1 - grey) + bg.mean(2, keepdims=True) * grey
    for _ in range(int(rng.integers(0, 25))):
        c, z, t = rng.uniform(0, SIZE, 2), rng.uniform(5, 220, 2) * rng.uniform(.3, 1), rng.uniform(0, 180); f = tuple(float(v) for v in col()); kind = rng.integers(4)
        if kind < 2: cv2.fillPoly(bg, [np.int32(cv2.boxPoints((tuple(map(float, c)), tuple(map(float, z)), float(t))))], f, cv2.LINE_AA)
        elif kind == 2: cv2.ellipse(bg, (tuple(map(float, c)), tuple(map(float, z)), float(t)), f, -1 if rng.random() < .6 else int(rng.integers(1, 8)), cv2.LINE_AA)
        else: cv2.fillPoly(bg, [np.int32(c + rng.normal(0, z.mean() / 2, (int(rng.integers(3, 7)), 2)))], f, cv2.LINE_AA)
    bg += cv2.GaussianBlur(rng.normal(0, rng.uniform(0, 40), (h, w, 1)).astype(np.float32), (0, 0), rng.uniform(.5, 2))[..., None]
    dark = (cv2.erode((im.max(2) < 3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~keep; im[dark] = bg.clip(0, 255)[dark].astype(np.uint8); return im


def stray(im, keep, rng):
    """Lines that are not the cable, drawn behind it."""
    o = im.copy()
    for _ in range(rng.integers(0, 6)):
        p = rng.uniform(-50, SIZE + 50, 2); d = rng.uniform(0, 6.28); q = [p]
        for _ in range(int(rng.integers(4, 30))): d += rng.normal(0, .25); p = p + 25 * np.array([np.cos(d), np.sin(d)]); q.append(p)
        cv2.polylines(o, [np.int32(q)], False, tuple(int(v) for v in rng.integers(0, 256, 3)), int(rng.integers(1, 6)), cv2.LINE_AA)
    im[~keep] = o[~keep]; return im


def sample(D, i, seed, aug):
    """Picture, hints, label maps, and nodes of picture i."""
    rng = np.random.default_rng(seed); im = D.get(i); nd = D.nodes[i].copy(); g, row = D.rig[i], D.cam[i]; only_floor = aug and not D.wall[i] and rng.random() < .4
    end = g[3:6] + rng.normal(0, .005, 3); region = reachable(row, g[:3], end, g[6]); a, ok = project(row, g[:3]); e, _ = project(row, end)
    if only_floor: region &= cv2.dilate(floor(row, g[7]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ends = [a if ok else None, e]; region = region.astype(np.float32)
    if aug:
        keep = np.zeros((SIZE, SIZE), np.uint8)
        for p, q in zip(nd[:-1], nd[1:]):
            if p[2] > 0 and q[2] > 0: cv2.line(keep, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, int(max(p[2], q[2])) + 3)
        im = clutter(im, keep > 0, rng); im = stray(im, keep > 0, rng)
        k = float(np.exp(rng.uniform(-.35, .5))); t = rng.uniform(-3.14, 3.14) if not D.wall[i] else rng.uniform(-.25, .25); c = SIZE / 2; ca, sa = np.cos(t) * k, np.sin(t) * k
        A = np.array([[ca, -sa, c - ca * c + sa * c + rng.uniform(-60, 60)], [sa, ca, c - sa * c - ca * c + rng.uniform(-60, 60)]]); turn = lambda p: p @ A[:, :2].T + A[:, 2]
        im = cv2.warpAffine(im, A, (SIZE, SIZE), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); nd[:, :2] = turn(np.clip(nd[:, :2], -1e5, 1e5)); nd[:, 2] *= k
        region = cv2.warpAffine(region, np.column_stack([A[:, :2], A[:, 2] / 2]), (OUT, OUT)); ends = [None if p is None else turn(p) for p in ends]
        if rng.random() < .5: im = im[:, ::-1].copy(); nd[:, 0] = SIZE - nd[:, 0]; region = region[:, ::-1].copy(); ends = [None if p is None else np.array([SIZE - p[0], p[1]]) for p in ends]
        nd[~((nd[:, :2] > 0).all(1) & (nd[:, :2] < SIZE).all(1)), 2] = 0
    region = region > .5
    if only_floor:                                          # the cable counts only where we search for it
        q = (nd[:, :2] / 2).astype(int).clip(0, OUT - 1); nd[~region[q[:, 1], q[:, 0]], 2] = 0
        k = np.nonzero(nd[:, 2] == 0)[0]; k = k[k < len(nd) - 3]; nd[: (k.max() + 1 if len(k) else 0), 2] = 0      # keep the last stretch, next to the animal
    return im, hints(region, *ends), np.stack(target(nd)).astype(np.float32), nd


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
        self.stem = nn.Sequential(nn.Conv2d(5, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(True)); self.hint = nn.Conv2d(3, w, 5, 1, 2); self.down = nn.ModuleList(c(k[i], k[i + 1], 2) for i in range(6))
        self.mid = nn.TransformerEncoder(nn.TransformerEncoderLayer(k[-1], 6, 2 * k[-1], 0.0, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.up = nn.ModuleList(c(k[i + 1] + k[i], k[i]) for i in reversed(range(6))); self.out = nn.Conv2d(w, 5, 1)

    def forward(self, x, hint):
        """x: picture in the searched region (B, 3, 640, 640), hint (B, 3, 320, 320)."""
        x = x * F.interpolate(hint[:, :1], scale_factor=2, mode="nearest"); B, _, H, W = x.shape; y, z = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device), torch.linspace(-1, 1, W, device=x.device), indexing="ij")
        x = self.stem(torch.cat([x * 2 - 1, y.expand(B, 1, H, W), z.expand(B, 1, H, W)], 1)) + self.hint(hint); s = []
        for d in self.down: s.append(x); x = d(x)
        h, w = x.shape[2:]; x = self.mid(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, -1, h, w)
        for u in self.up: k = s.pop(); x = u(torch.cat([F.interpolate(x, size=k.shape[2:], mode="nearest"), k], 1))
        return self.out(x)                     # mask logit, position, log width, direction x, y


def follow(o, end, step=2.0, gap=60.0):
    """Walk along the cable from the animal's end (pixel in the 640 picture) towards the commutator.
    o: network output (5, h, w), numpy. Returns points (x, y, width) in 640 px, ordered commutator -> animal."""
    m = o[0] > 0; v, u = np.nonzero(m)
    if len(u) < 8: return np.zeros((0, 3))
    X = np.column_stack([u, v]).astype(float); s = o[1][v, u]; w = np.exp(o[2][v, u]) / 2; D = np.column_stack([o[3][v, u], o[4][v, u]]); D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    grid = np.full(m.shape, -1); grid[v, u] = np.arange(len(u)); used = np.zeros(len(u), bool); H, W = m.shape
    def near(c, r):
        a, b, e, f = max(0, int(c[1] - r)), int(c[1] + r) + 2, max(0, int(c[0] - r)), int(c[0] + r) + 2; k = grid[a:b, e:f].ravel(); k = k[k >= 0]; return k[((X[k] - c) ** 2).sum(1) <= r * r]
    k = near(np.asarray(end) / 2, 20); i = k[np.argmin(((X[k] - np.asarray(end) / 2) ** 2).sum(1))] if len(k) else int(np.argmax(s))
    c, d, at = X[i].copy(), -D[i], s[i]; path, wide = [c.copy()], [w[i]]
    for _ in range(int(4 * (H + W) / step)):
        q = c + step * d; r = max(2.5, .6 * wide[-1]); k = near(q, r); g = k[(-D[k] @ d > .3) & (np.abs(s[k] - at) < .1) & ~used[k]] if len(k) else k
        if len(g):
            t = -D[g].mean(0); t /= np.linalg.norm(t) + 1e-9; d = d * .4 + t * .6; d /= np.linalg.norm(d) + 1e-9; off = X[g].mean(0) - q; nrm = np.array([-d[1], d[0]]); c = q + nrm * (off @ nrm) * .7
        else:
            # Folded back, crossed or hidden: go on at the piece not passed yet whose position fits best.
            g = np.nonzero(~used & (s < at + .01))[0]
            if not len(g): break
            far = np.linalg.norm(X[g] - c, axis=1); j = np.argmin(far + 250 * np.abs(at - s[g])); j, far = g[j], far[j]
            if far > gap or at - s[j] > .35: break
            g = near(X[j], max(2.0, .8 * w[j])); g = g[np.abs(s[g] - s[j]) < .03]; g = g if len(g) else np.array([j]); c = X[g].mean(0); d = -D[j]
        at = min(at, .5 * at + .5 * float(np.median(s[g]))); k = near(c, max(r, 1.3 * np.median(w[g])) + 1); used[k[s[k] > at - .01]] = True; used[g] = True
        path.append(c.copy()); wide.append(np.median(w[g]))
    return np.column_stack([np.array(path) * 2, np.array(wide) * 2])[::-1]


def space(p, n=N):
    """n points evenly spaced along a followed path."""
    if len(p) < 4: return np.zeros((n, 4), np.float32)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))] + np.arange(len(p)) * 1e-6; x = np.linspace(0, s[-1], n); return np.column_stack([*(np.interp(x, s, p[:, j]) for j in range(3)), np.ones(n)]).astype(np.float32)


def outline(o, end):
    """Network output (5, h, w) tensor -> N points: pixel x, y in the 640 picture, width in pixels, found (0/1)."""
    return space(follow(o.float().cpu().numpy(), end))


def truth(nd):
    """Reference outline at the same N positions."""
    s, inside = arc(nd); i = np.nonzero(inside)[0]
    if len(i) < 2: return np.zeros((N, 4), np.float32)
    x = np.linspace(0, 1, N); g = lambda v: np.interp(x, s[i], v[i]); return np.stack([g(nd[:, 0]), g(nd[:, 1]), g(nd[:, 2]), g(nd[:, 3].astype(float)) > .5], 1).astype(np.float32)


def to_input(S, dev):
    return torch.from_numpy(np.stack([s[0] for s in S])).to(dev).permute(0, 3, 1, 2).float() / 255, torch.from_numpy(np.stack([s[1] for s in S])).to(dev)


@torch.no_grad()
def check(net, D, idx, bad=False, dev="cuda"):
    """Error of the followed outline (pixels of a 640 picture): beside the true curve, and point by point along it."""
    net.eval(); B, E, full = [], [], []; torch.manual_seed(0)
    for j in np.array_split(idx, max(1, len(idx) // 16)):
        S = [sample(D, i, int(i), bad) for i in j]; x, h = to_input(S, dev); x = spoil(x) if bad else x
        with torch.autocast(dev): o = net(x, h)
        for i, k, s in zip(j, o, S):
            t = truth(s[3]); nd = s[3]; c = nd[nd[:, 2] > 0, :2]
            if len(c) < 8 or t[:, 3].mean() < .3: continue
            y, x0 = np.unravel_index(s[1][2].argmax(), (OUT, OUT)); r = outline(k, (x0 * 2, y * 2))
            if not r[:, 3].any(): full.append(0); E.append(np.full(N, 999.)); continue
            c = np.column_stack([np.interp(np.linspace(0, len(c) - 1, 600), np.arange(len(c)), c[:, q]) for q in (0, 1)]); l = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
            B.append(np.linalg.norm(r[:, None, :2] - c[None], axis=2).min(1)); E.append(np.linalg.norm(r[:, :2] - t[:, :2], axis=1)); full.append(l(r[:, :2]) / l(c))
    e = np.array([np.median(v) for v in E]); B = np.concatenate(B); return f"beside px median {np.median(B):.1f} 90% {np.quantile(B, .9):.1f} | along px median {np.median(e):.1f} 90% {np.quantile(e, .9):.1f} | whole cable followed {np.mean(np.abs(np.array(full) - 1) < .1):.2f}"


def train(path, out, steps=12000, batch=20, dev="cuda", exclude_held=False):
    D = Pictures(path); val = np.isin(D.ep, np.unique(D.ep)[::15]); use = ~D.held if exclude_held else np.ones(len(D.ep), bool); tr, va = np.nonzero(~val & use)[0], np.nonzero(val)[0]; va = va[:: max(1, len(va) // 200)]; rng = np.random.default_rng(0)
    torch.manual_seed(0); net = Finder().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, steps, pct_start=.1); sc = torch.amp.GradScaler(dev)
    def make(k): return [sample(D, i, int(s), True)[:3] for i, s in k]
    t0 = time.time(); tot = 0.0; q = []; print(f"{len(tr)} pictures, {len(np.unique(D.ep[tr]))} rigs", flush=True)
    with ThreadPoolExecutor(8) as ex:
        for s in range(1, steps + 1):
            while len(q) < 12: q.append(ex.submit(make, list(zip(rng.choice(tr, batch), rng.integers(1 << 31, size=batch)))))
            b = q.pop(0).result(); x, h = to_input(b, dev); m, a, w, dx, dy = torch.from_numpy(np.stack([v[2] for v in b])).to(dev).unbind(1)
            net.train()
            with torch.autocast(dev): o = net(spoil(x), h)
            o = o.float(); p = torch.sigmoid(o[:, 0]); n = m.sum().clamp(min=1); dice = 1 - (2 * (p * m).sum((1, 2)) + 1) / (p.sum((1, 2)) + m.sum((1, 2)) + 1)
            bce = F.binary_cross_entropy_with_logits(o[:, 0], m, pos_weight=torch.tensor(3., device=dev)); pos = ((o[:, 1] - a).abs() * m).sum() / n; wid = ((o[:, 2] - w.clamp(min=.2).log()).abs() * m).sum() / n
            way = ((1 - (F.normalize(o[:, 3:], dim=1) * torch.stack([dx, dy], 1)).sum(1)) * m).sum() / n
            loss = dice.mean() + 2 * bce + 3 * pos + .3 * wid + way; opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); sch.step(); tot += loss.item()
            if s % (steps // 6) == 0: print(f"  step {s} loss {tot/(steps//6):.3f} {time.time()-t0:.0f}s new rigs {check(net, D, va)}", flush=True); tot = 0.0; torch.save({"state": net.state_dict(), "kind": "finder"}, out)
    return net


def load(path, dev="cuda"):
    z = torch.load(path, map_location=dev, weights_only=True); net = Finder().to(dev); net.load_state_dict(z["state"]); return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("data", nargs="?"); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--exclude-held", action="store_true"); a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); net = train(a.data, a.out, a.steps, exclude_held=a.exclude_held) if a.data else load(a.out)
    for t in ("data/pic_round3", "data/pic_ribbon20"):
        D = Pictures(t); i = np.arange(len(D.ep))
        for tag, sel in (("top", ~D.wall), ("wall", D.wall)): print(os.path.basename(t), tag, "clean:", check(net, D, i[sel]), "\n" + " " * 20 + "spoiled:", check(net, D, i[sel], True), flush=True)
