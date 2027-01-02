"""Reads cable twist from the cable's outline in any number of calibrated cameras.

Each camera gives the cable as a curve in its picture, ordered from commutator to animal, plus its apparent
width. Picture positions are turned into viewing directions, so top cameras and wall fisheyes look the same
to the network. About 2 s of pictures are combined, knowing how far animal and motor turned between them.
Turn counts themselves are never given as a hint: accuracy is always compared with a run without cameras.

python -m commsim.outline models/outline.pt data/shape_a data/shape_b [--exclude-held]
"""
import argparse, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .vision import NG, STEP, at_candidates, scores, wrap

N, T = 40, 10                               # outline points per camera, pictures per clip (0.2 s apart)
SCALE = torch.tensor([1, 300, 300, 1, 1, 2, 1.])     # rig vector: round, width, thickness, length, height, arena radius, rat


def camera_set(rig, kind, gen=None):
    """Camera centres, optical axes, view half-angles and pixel sizes (radians): (B, C, ...). kind: random | top | walls | all."""
    B, d = len(rig), rig.device; u = lambda a, b, *s: a + (b - a) * torch.rand(B, *s, device=d, generator=gen)
    H, R = rig[:, 4], rig[:, 5]; rnd = kind == "random"
    a, o = (u(0, 6.2832), u(0, .4)) if rnd else (u(0, 0), u(.1, .1))
    top = torch.stack([o * a.cos(), o * a.sin(), H + (u(-.1, .6) if rnd else 0)], 1); aim = top * torch.tensor([1, 1, 0.], device=d) * (u(0, 1)[:, None] if rnd else 1)
    half = torch.atan2(R * 1.05 + (top[:, :2] - aim[:, :2]).norm(dim=1), top[:, 2])
    P, A, W, px = [top], [F.normalize(aim - top, dim=1)], [half], [half * 2 / 960]
    b = u(0, 6.2832) if rnd else u(0, 0)
    for i in range(2):
        g = b + 1.5708 * i + (u(-.5, .5) if rnd else 0); z = u(.3, .55) if rnd else u(.48, .48); t = u(-.6, .2) if rnd else u(-.349, -.349)
        P.append(torch.stack([R * g.cos(), R * g.sin(), z], 1)); A.append(torch.stack([-g.cos() * t.cos(), -g.sin() * t.cos(), t.sin()], 1))
        W.append(torch.full((B,), 1.5708, device=d)); px.append(torch.full((B,), 3.1416 / 1280, device=d))
    on = torch.ones(B, 3, dtype=torch.bool, device=d)
    if rnd:
        on = torch.rand(B, 3, device=d, generator=gen) < .75; on[torch.arange(B, device=d), torch.randint(3, (B,), device=d, generator=gen)] = True
        on &= torch.rand(B, 1, device=d, generator=gen) > .15             # sometimes no camera: teaches what can be guessed without looking
    if kind in ("top", "walls", "none"): on[:] = torch.tensor({"top": [1, 0, 0], "walls": [0, 1, 1], "none": [0, 0, 0]}[kind], device=d).bool()
    return torch.stack(P, 1), torch.stack(A, 1), torch.stack(W, 1), torch.stack(px, 1), on


def resample(q, w, ok):
    """q (B, M, 3) unit directions along the cable, w (B, M) angular width, ok: inside the picture.
    N points evenly spaced along the visible outline: a picture does not tell which cable point is which."""
    step = (q[:, 1:] - q[:, :-1]).norm(dim=2) * (ok[:, 1:] & ok[:, :-1]); s = torch.cat([torch.zeros_like(step[:, :1]), step.cumsum(1)], 1)
    s = s + torch.arange(s.shape[1], device=s.device) * 1e-6; seen = s[:, -1:] - s[:, :1] > .02
    x = s[:, -1:] * torch.linspace(0, 1, N, device=s.device); i = torch.searchsorted(s.contiguous(), x.contiguous(), right=True).clamp(1, s.shape[1] - 1)
    a, b = s.gather(1, i - 1), s.gather(1, i); f = ((x - a) / (b - a)).clamp(0, 1); g = lambda v: v.gather(1, i - 1) * (1 - f) + v.gather(1, i) * f
    return torch.stack([g(q[..., k]) for k in range(3)], 2), g(w), seen[:, 0]


def observe(P, M, rig, cams, noise=1.5, hide=0.0):
    """Ideal picture of the cable in each camera, with pixel noise. P, M (B, 76, 3) -> (B, C, N, 5), camera seen (B, C)."""
    C, A, W, px, on = cams; B, K = C.shape[:2]; out, vis = [], []
    half = (rig[:, 1] / 2)[:, None, None] * M
    for k in range(K):
        v = P - C[:, k, None]; r = v.norm(dim=2); q = v / r[..., None]; ok = (q * A[:, k, None]).sum(2) > W[:, k, None].cos()
        e = half - (half * q).sum(2, keepdim=True) * q; w = torch.where(rig[:, :1] > .5, rig[:, 1:2] / r, 2 * e.norm(dim=2) / r)
        q = F.normalize(q + torch.randn_like(q) * (px[:, k, None, None] * noise), dim=2); o, w, seen = resample(q, w, ok)
        w = (w + torch.randn_like(w) * px[:, k, None] * noise).clamp(0)
        m = torch.ones_like(w)
        if hide:                                        # part of the outline covered by the animal, glare or a detector miss
            c, l = torch.rand(B, 1, device=w.device), torch.rand(B, 1, device=w.device) * hide * (torch.rand(B, 1, device=w.device) < .5)
            m = ((torch.linspace(0, 1, N, device=w.device) - c).abs() > l / 2).float()
        out.append(torch.cat([o, (w * 20)[..., None], torch.ones_like(w)[..., None]], 2) * m[..., None]); vis.append(on[:, k] & seen)
    return torch.stack(out, 1), torch.stack(vis, 1)


def describe(obs, centre, rig, pos, heading):
    """Outline relative to the straight line commutator -> animal, as each camera sees it. Twist shows up as a
    small bulge beside that line, which would be lost in raw viewing directions. Returns features (B, C, N, 5),
    camera placement (B, C, 9) and heading, both relative to the horizontal direction commutator -> animal."""
    top = torch.stack([0 * pos[:, 0], 0 * pos[:, 0], rig[:, 4]], 1); a, b = top[:, None] - centre, pos[:, None] - centre
    da, db = a.norm(dim=2, keepdim=True), b.norm(dim=2, keepdim=True); u = a / da; n = torch.cross(a / da, b / db, dim=2); sn = n.norm(dim=2, keepdim=True); n = n / sn.clamp(min=1e-4); t = torch.cross(n, u, dim=2)
    full = torch.atan2(sn, (a * b).sum(2, keepdim=True) / (da * db)).clamp(min=.05); q = obs[..., :3]; d = lambda v: (q * v[:, :, None]).sum(3)
    along = torch.atan2(d(t), d(u)) / full; dist = da + (db - da) * along.clamp(0, 1); side = torch.asin(d(n).clamp(-1, 1)) * dist       # about metres beside the line
    wide = obs[..., 3] * dist * (rig[:, 0] < .5)[:, None, None]          # a round cable looks equally wide at any twist, and measuring 1-2 px is unreliable
    seen = obs[..., 4]; f = torch.stack([along * seen, side * seen, wide * seen, torch.gradient(along, dim=2)[0] * seen, seen], 3)
    e = pos[:, :2] / pos[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-4); rot = lambda v: torch.cat([(v[..., :2] * e[:, None]).sum(2, keepdim=True), v[..., 1:2] * e[:, None, :1] - v[..., :1] * e[:, None, 1:], v[..., 2:]], 2)
    return f, torch.cat([rot(centre), rot(n), da, db, full], 2), heading - torch.atan2(e[:, 1], e[:, 0]) / (2 * np.pi)


def rough(obs, amount):
    """Errors of a real cable finder: wrong width (partly the same in all pictures of a clip), points shifted along the cable, ends cut off."""
    B, C = obs.shape[:2]; d = obs.device; n = B // T; r = lambda *s: torch.randn(*s, device=d); a = amount * torch.rand(n, 1, 1, 1, device=d).expand(-1, T, C, -1).reshape(B, C, 1)
    wave = lambda: F.interpolate(r(B * C, 1, 7), size=N, mode="linear", align_corners=True).view(B, C, N)
    w = obs[..., 3] * (a * (.25 * wave() + .2 * r(B, C, 1) + .2 * r(n, 1, C, 1).expand(-1, T, -1, -1).reshape(B, C, 1))).exp() + a * .02 * wave().abs()
    lo, hi = a * .08 * torch.rand(B, C, 1, device=d), 1 - a * .08 * torch.rand(B, C, 1, device=d); x = lo + (hi - lo) * torch.linspace(0, 1, N, device=d); x = (x + a * .012 * wave()).clamp(0, 1) * (N - 1)
    i = x.long().clamp(0, N - 2); f = (x - i)[..., None]; g = torch.cat([obs[..., :3], w[..., None], obs[..., 4:]], -1); j = i[..., None].expand(-1, -1, -1, 5); o = g.gather(2, j) * (1 - f) + g.gather(2, j + 1) * f
    return torch.cat([F.normalize(o[..., :3], dim=-1) * (o[..., 4:] > 0), o[..., 3:4], (o[..., 4:] > .5).float()], -1)


class OutlineNet(nn.Module):
    def __init__(self, h=384, arch="mlp"):
        super().__init__(); act, dp = nn.SiLU, lambda: nn.Dropout(.1); self.arch = arch
        self.cond = nn.Sequential(nn.Linear(13, h), act(), nn.Linear(h, h), act())
        if arch == "conv":
            self.curve = nn.Sequential(
                nn.Conv1d(5, 64, 5, padding=2), act(),
                nn.Conv1d(64, 128, 5, padding=2, stride=2), act(),
                nn.Conv1d(128, 128, 3, padding=1), act(),
                nn.Conv1d(128, 128, 3, padding=1, stride=2), act(),
                nn.Conv1d(128, 128, 3, padding=1), act(),
            )
            cam_in = 128 * 6 + 9 + h
        else:
            cam_in = N * 5 + 9 + h
        self.cam = nn.Sequential(nn.Linear(cam_in, 768), act(), dp(), nn.Linear(768, h), act())
        self.join = nn.Sequential(nn.Linear(3 * h, 768), act(), dp(), nn.Linear(768, h), act())
        self.rnn = nn.GRU(h + 2, h, batch_first=True); self.head = nn.Sequential(nn.Linear(2 * h, h), act(), dp(), nn.Linear(h, NG))
        self.register_buffer("scale", SCALE); self.register_buffer("mu", torch.zeros(N, 5)); self.register_buffer("sd", torch.ones(N, 5)); self.register_buffer("temp", torch.ones(()))

    def encode(self, obs, vis, centre, rig, pos, heading, f):
        """One picture time -> code. heading and f in turns; f is the known fractional part of the twist."""
        o, place, heading = describe(obs, centre, rig, pos, heading); o = ((o - self.mu) / self.sd).clamp(-6, 6); a, p = 2 * np.pi * heading, 2 * np.pi * f
        c = self.cond(torch.cat([rig * self.scale, pos[:, :2].norm(dim=1, keepdim=True) * 4, pos[:, 2:], a.cos()[:, None], a.sin()[:, None], p.cos()[:, None], p.sin()[:, None]], 1))
        B, K = vis.shape
        if self.arch == "conv":
            u = self.curve(o.reshape(B * K, N, 5).transpose(1, 2))
            feat = torch.cat([u.mean(2), u.amax(2), F.adaptive_avg_pool1d(u, 4).flatten(1)], 1).view(B, K, -1)
        else:
            feat = o.flatten(2)
        x = self.cam(torch.cat([feat, place, c[:, None].expand(-1, K, -1)], 2)) * vis[..., None]
        return self.join(torch.cat([x.sum(1), x.amax(1), c], 1))

    def combine(self, z, step):
        first = torch.zeros_like(step); first[:, 0] = 1; r, _ = self.rnn(torch.cat([z, (step * (1 - first))[..., None], first[..., None]], 2))
        return self.head(torch.cat([z, r], 2))


FLIP = torch.tensor([1, -1, 1.])


def mirrored(obs, centre, pos, heading, f):
    """Reflect the world in the x-z plane. Twist changes sign exactly."""
    s = FLIP.to(obs.device); return torch.cat([obs[..., :3] * s, obs[..., 3:]], -1), centre * s, pos * s, -heading, -f


def set_scale(net, D, idx, kind):
    """Mean and spread of every outline feature, so that small bulges weigh as much as large positions."""
    q, _, _ = D.clips(idx, kind); o, place, _ = describe(q[0], q[2], q[3], q[4], q[5]); o = o[q[1]]; net.mu.copy_(o.mean(0)); net.sd.copy_(o.std(0) + 1e-3)


class Shapes:
    def __init__(self, paths, dev="cuda"):
        z = [np.load(p + ".npz") for p in paths]; g = lambda k: np.concatenate([q[k] for q in z]); self.ep, self.held, t, seg = g("ep"), g("held"), g("t"), g("seg")
        new = np.ones(len(t), bool); new[1:] = (np.diff(self.ep) != 0) | (np.diff(seg) != 0) | (np.diff(t) != 1)
        self.age = np.arange(len(t)) - np.maximum.accumulate(np.where(new, np.arange(len(t)), 0))       # pictures since the last loss
        k = lambda n: torch.from_numpy(g(n)); self.dev = dev; self.P, self.M, self.rig, self.S = k("P").to(dev), k("M").to(dev), k("rig").to(dev), k("S").to(dev)
        self.O, self.ok, self.C = (k("O").to(dev), k("ok").to(dev), k("centre").to(dev)) if all("centre" in q for q in z) else (None, None, None)

    def clips(self, last, kind, gen=None, hide=0.0, noise=1.5):
        """Clips ending at pictures `last` -> network inputs for every picture, (B, T) layout."""
        B, d = len(last), self.dev; i = last[:, None] - torch.arange(T - 1, -1, -1, device=d); n = i.reshape(-1); e = lambda v: v.repeat_interleave(T, 0)
        rig = self.rig[last]; cams = camera_set(rig, kind, gen); P, M, pos = self.P[n], self.M[n].float(), self.S[n, :3] + torch.randn(B * T, 3, device=d) * .003
        real = self.O is not None and kind == "random" and noise == 0          # outlines found in pictures, with their cameras
        if real: cams = (self.C[last], *cams[1:])
        y = self.S[n, 4]; x = y + torch.randn_like(y) * .008; f = wrap(x); yaw = self.S[n, 3] + torch.randn_like(y) * .008
        obs, vis = (self.O[n], self.ok[n] & e(cams[4])) if real else observe(P, M, e(rig), [e(v) for v in cams], noise, hide); centre = e(cams[0])
        return [obs, vis, centre, e(rig), pos, yaw, f], x.view(B, T), y


def forward(net, q, x, sym=False):
    """Grid log-density for every picture of every clip, (B, T, NG)."""
    B = len(x); s = torch.zeros_like(x); s[:, 1:] = x[:, 1:] - x[:, :-1]; g = net.combine(net.encode(*q).view(B, T, -1), s)
    if not sym: return g
    o, v, c, r, p, h, f = q; o, c, p, h, f = mirrored(o, c, p, h, f); return (g + net.combine(net.encode(o, v, c, r, p, h, f).view(B, T, -1), -s).flip(2)) / 2


@torch.no_grad()
def evaluate(net, D, last, kind, hide=0.0, noise=1.5):
    net.eval(); gen = torch.Generator(D.dev).manual_seed(0); torch.manual_seed(0); L, Fr, Y = [], [], []
    for j in last.split(512):
        q, x, y = D.clips(j, kind, gen, hide, noise); g = forward(net, q, x, True)[:, -1] * net.temp; f = q[-1].view(len(j), T)[:, -1]
        L.append(at_candidates(g, f).log_softmax(1)); Fr.append(f); Y.append(y.view(len(j), T)[:, -1])
    return [torch.cat(v).cpu().numpy() for v in (L, Fr, Y)]


def train(paths, out, exclude_held=False, steps=12000, batch=256, kind="random", dev="cuda", found=None, start=None, arch="mlp"):
    """found: data with outlines from the cable finder, used for a quarter of each batch. start: model to continue from."""
    D = Shapes(paths, dev); R = Shapes(found, dev) if found else None; ok = (D.age >= T - 1) & (~D.held if exclude_held else True); val = np.isin(D.ep, np.unique(D.ep)[::12])
    tr, va = (torch.tensor(np.nonzero(ok & m)[0], device=dev) for m in (~val, val)); va = va[:: max(1, len(va) // 4000)]
    if R:
        fok = (R.age >= T - 1) & (~R.held if exclude_held else True); fval = np.isin(R.ep, np.unique(R.ep)[::8])
        fr, fva = (torch.tensor(np.nonzero(fok & m)[0], device=dev) for m in (~fval, fval))
    else:
        fr = fva = None
    print(f"{len(tr)} training clips from {len(np.unique(D.ep[ok & ~val]))} rigs", flush=True)
    if start:
        z0 = torch.load(start, map_location=dev, weights_only=True); arch = z0.get("arch", arch)
    torch.manual_seed(0); net = OutlineNet(arch=arch).to(dev); set_scale(net, D, tr[:: max(1, len(tr) // 1000)], kind)
    if start: net.load_state_dict(z0["state"]); net.temp.fill_(1.0)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.03)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4 if start else 1.5e-3, steps, pct_start=.1); G = torch.arange(NG, device=dev); w = torch.linspace(.5, 1.5, T, device=dev); t0 = time.time(); tot = 0.0
    for s in range(1, steps + 1):
        net.train(); j = tr[torch.randint(len(tr), (batch,), device=dev)]; q, x, y = D.clips(j, kind, None, .5, float(.5 + 2.5 * np.random.rand())); q[0] = rough(q[0], 1.0)
        if R:
            h = batch // 4; q2, x2, y2 = R.clips(fr[torch.randint(len(fr), (h,), device=dev)], "random", noise=0); q = [torch.cat([a[:(batch - h) * T], b]) for a, b in zip(q, q2)]; x, y = torch.cat([x[:batch - h], x2]), torch.cat([y[:(batch - h) * T], y2])
        m = (torch.rand(batch, device=dev) < .5); e = m.repeat_interleave(T); o, v, c, r, p, h, f = q; o2, c2, p2, h2, f2 = mirrored(o, c, p, h, f)
        pick = lambda a, b: torch.where(e.view(-1, *[1] * (a.dim() - 1)), a, b); f = pick(f2, f); q = [pick(o2, o), v, pick(c2, c), r, pick(p2, p), pick(h2, h), f]
        y = pick(-y, y); x = torch.where(m[:, None], -x, x); g = forward(net, q, x).reshape(-1, NG).float(); k = ((y - f).round().clamp(-5, 5) + 5).long()
        soft = torch.exp(-.5 * ((G - (f + k - 5)[:, None] / STEP - NG // 2) / 1.2) ** 2)
        l = .5 * F.cross_entropy(at_candidates(g, f), k, reduction="none") + .5 * F.cross_entropy(g, soft / soft.sum(1, keepdim=True), reduction="none"); loss = (l.view(batch, T) * w).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); tot += loss.item()
        if s % (steps // 6) == 0:
            r = {k: scores(*evaluate(net, D, va, k)) for k in ("all", "none")}
            extra = ""
            if R:
                rf = scores(*evaluate(net, R, fva, "random", 0.0, 0.0)); extra = f" | found: exact {rf['exact']} sign {rf['sign_ok']} nll {rf['nll']}"
            print(f"  step {s} loss {tot/(steps//6):.3f} {time.time()-t0:.0f}s | new rigs, cameras: exact {r['all']['exact']} sign {r['all']['sign_ok']} | without: {r['none']['exact']} {r['none']['sign_ok']}{extra}", flush=True); tot = 0.0
            torch.save({"state": net.state_dict(), "kind": "outline", "arch": arch}, out)
    lp, f, y = evaluate(net, R, fva, "random", 0.0, 0.0) if R else evaluate(net, D, va, "random", .5)
    k = torch.from_numpy(np.clip(np.round(y - f), -5, 5).astype(int) + 5); a = np.arange(.3, 2.01, .05)
    net.temp.fill_(float(a[np.argmin([F.cross_entropy(torch.from_numpy(lp) * b, k).item() for b in a])])); torch.save({"state": net.state_dict(), "kind": "outline", "arch": arch}, out); print(f"temperature {net.temp.item():.2f}"); return net


def load(path, dev="cuda"):
    z = torch.load(path, map_location=dev, weights_only=True); net = OutlineNet(arch=z.get("arch", "mlp")).to(dev); net.load_state_dict(z["state"]); return net.eval()


def report(net, paths, dev="cuda"):
    for p in paths:
        D = Shapes([p], dev); last = torch.tensor(np.nonzero(D.age >= T - 1)[0], device=dev)
        for kind in ("none", "top", "walls", "all"):
            s = scores(*evaluate(net, D, last, kind)); print(f"{os.path.basename(p):16s} cameras {kind:6s} exact {s['exact']:.3f} within1 {s['within1']:.3f} sign {s['sign_ok']:.3f} | sure {s['sure_share']:.2f} of the time, then right {s['sure_exact']:.3f}", flush=True)
        s = scores(*evaluate(net, D, last, "all", .5, 3.0)); print(f"{os.path.basename(p):16s} all, partly hidden, 3 px noise: exact {s['exact']:.3f} sign {s['sign_ok']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("data", nargs="*"); ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--kind", default="random"); ap.add_argument("--found", nargs="*"); ap.add_argument("--start"); ap.add_argument("--arch", default="mlp", choices=["mlp", "conv"])
    ap.add_argument("--exclude-held", action="store_true"); ap.add_argument("--test", nargs="*", default=["data/shape_round3", "data/shape_ribbon20"]); a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); net = train(a.data, a.out, a.exclude_held, a.steps, kind=a.kind, found=a.found, start=a.start, arch=a.arch) if a.data else load(a.out); report(net, a.test)
