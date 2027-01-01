"""General twist reader: a short clip + rig/motion conditions -> probability of each whole-turn count.

Every 0.2 s one picture (two normalised views) is encoded; a recurrent layer then combines the last
T pictures, knowing exactly how far animal and motor turned between them. Heading and motor angle
already fix the fractional part f of the twist, so the only unknown is the integer k in twist = f + k.
The network outputs a smooth log-density over twist, which is read at the candidates f + k.

python -m commsim.vision models/clip.pt data/clip_a data/clip_b            clip model
python -m commsim.vision models/single.pt data/clip_a data/clip_b --single  same network, one picture at a time
Add --exclude-held for the generalisation experiment (no cables like the two target cables).
"""
import argparse, os, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .geometry import NAMES, SIGNED, STIFF, HIST, WIDE, NEAR, views, conditions

K = np.arange(-5, 6)                       # candidate whole turns
STEP, NG = 0.25, 49                        # density grid: -6 .. 6 turns
NC = len(NAMES) + 4
T, PERIOD = 12, 0.2                         # pictures per clip, seconds between them


def wrap(x):
    return (x + .5) % 1.0 - .5


def add_phase(c, f):
    """Append the known fraction f and, from it, the cable's orientation at the commutator."""
    h = np.arctan2(c[:, NAMES.index("head_sin")], c[:, NAMES.index("head_cos")]); t = h - 2 * np.pi * f
    return np.column_stack([c, np.cos(2 * np.pi * f), np.cos(2 * t), np.sin(2 * np.pi * f), np.sin(2 * t)]).astype(np.float32)


SG = np.concatenate([np.where(SIGNED, -1., 1.), [1, 1, -1, -1]])


class Block(nn.Module):
    """Residual block whose features are scaled and shifted by the conditions (FiLM)."""
    def __init__(self, a, b, s, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b)
        self.c2, self.b2 = nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b)
        self.g = nn.Identity() if a == b and s == 1 else nn.Sequential(nn.Conv2d(a, b, 1, s, bias=False), nn.BatchNorm2d(b))
        self.film = nn.Linear(c, 2 * b); nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        g, b = self.film(c)[:, :, None, None].chunk(2, 1)
        return F.relu(y * (1 + g) + b + self.g(x))


class Tower(nn.Module):
    def __init__(self, w, c):
        super().__init__()
        k = [w, w, 2 * w, 4 * w, 6 * w, 8 * w]
        self.stem = nn.Sequential(nn.Conv2d(6, w, 5, 1, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU(True))
        self.b = nn.ModuleList([Block(k[i], k[i + 1], 2, c) for i in range(5)] + [Block(k[-1], k[-1], 1, c)])
        self.out = 2 * k[-1]

    def forward(self, x, c):
        n, _, h, w = x.shape
        y, z = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        x = self.stem(torch.cat([x, y.expand(n, 1, h, w), z.expand(n, 1, h, w)], 1))
        for b in self.b:
            x = b(x, c)
        return torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)


class TwistNet(nn.Module):
    def __init__(self, w=32, c=96, h=256):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(NC, c), nn.ReLU(True), nn.Linear(c, c), nn.ReLU(True))
        self.wide, self.near = Tower(w, c), Tower(w, c)
        self.join = nn.Sequential(nn.Linear(2 * self.wide.out + c, h), nn.ReLU(True), nn.Dropout(.2))
        self.rnn = nn.GRU(h + 2, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(True), nn.Dropout(.2), nn.Linear(h, NG))
        self.register_buffer("temp", torch.ones(()))          # fitted after training, see fit_temperature

    def encode(self, w, n, c):
        c = self.cond(c)
        return self.join(torch.cat([self.wide(w, c), self.near(n, c), c], 1))

    def combine(self, z, step):
        """z (B, T, h) picture codes, oldest first. step (B, T): known twist change since the previous picture."""
        first = torch.zeros_like(step); first[:, 0] = 1
        r, _ = self.rnn(torch.cat([z, step[..., None] * (1 - first[..., None]), first[..., None]], 2))
        return self.head(torch.cat([z, r], 2))


def at_candidates(g, f):
    """Read grid log-density g (N, NG) at f + k for every k in K."""
    x = (f[:, None] + torch.arange(-5, 6, device=g.device)) / STEP + NG // 2
    i = x.floor().long().clamp(0, NG - 2); a = (x - i).clamp(0, 1)
    return g.gather(1, i) * (1 - a) + g.gather(1, i + 1) * a


def to_t(x, dev):
    x = torch.from_numpy(x).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return torch.cat([(x[:, :3] - .5) * 2, x[:, 3:]], 1)


def mirror(w, n, c, sg):
    """Left-right reflection of the normalised scene. Twist changes sign exactly."""
    return w.flip(2), n.flip(2), c * sg


def degrade(w, n, clip, strength=1.0):
    """Camera faults seen in real recordings, constant within a clip: wrong exposure (clipped white floor or
    too dark), veil, sensor noise, blur, and a part of the scene outside the picture."""
    d = w.device; m = int(clip.max()) + 1; u = lambda *s: torch.rand(m, *s, device=d)[clip]
    k = u(1, 1, 1); gain = torch.where(k < .25 * strength, 1.3 + 1.5 * u(1, 1, 1), torch.where(k > 1 - .25 * strength, .12 + .4 * u(1, 1, 1), .8 + .4 * u(1, 1, 1)))
    tint, veil = .85 + .3 * u(3, 1, 1), .35 * u(1, 1, 1) * (u(1, 1, 1) < .3 * strength)
    sd = .002 + .06 * u(1, 1, 1) ** 2 * strength; blur = u(1, 1, 1) * (u(1, 1, 1) < .5 * strength)
    cut, tilt, edge = u(1, 1) < .25 * strength, (u(1, 1) - .5) * 1.6, .05 + .4 * u(1, 1); out = []
    for x, half in ((w, WIDE[1]), (n, NEAR[1])):
        h = x.shape[-1]; g = (torch.arange(h, device=d) + .5) / h * 2 * half - half
        y = (x[:, :3] + 1) / 2 * gain * tint; y = y * (1 - blur) + F.avg_pool2d(y, 3, 1, 1) * blur
        y = (veil + (1 - veil) * y + torch.randn_like(y) * sd).clamp(0, 1) * 2 - 1
        ok = x[:, 3:] * ~(cut & (g[None, None] + tilt * g[None, :, None] < -edge))[:, None]       # commutator side is cut off
        out.append(torch.cat([y * (ok > .5), ok], 1))
    return out


def augment(w, n, c, clip):
    w, n = degrade(w, n, clip); m = int(clip.max()) + 1; d = w.device; r = lambda *s: torch.rand(m, *s, device=d)[clip]
    perm = torch.stack([torch.randperm(3, device=d) for _ in range(m)])[clip]; perm = torch.where(r(1) < .3, perm, torch.arange(3, device=d))
    w, n = [torch.cat([x[:, :3].gather(1, perm[:, :, None, None].expand(-1, -1, *x.shape[2:])), x[:, 3:]], 1) for x in (w, n)]
    c = c.clone(); c[r() < .5, STIFF] = 0.0                                     # stiffness is usually unknown
    c[r() < .15, HIST] = 0.0; return w, n, c


def scores(lp, f, y):
    """lp: log-probabilities of each k. Chance level for `exact` is the share of the commonest k."""
    k = np.clip(np.round(y - f), -5, 5); g = K[lp.argmax(1)]; p = np.exp(lp.max(1)); b = np.abs(y) > .5; m = f + g; sure = p > .9
    q = dict(n=len(y), exact=np.mean(g == k), within1=np.mean(abs(g - k) <= 1), chance=np.bincount((k + 5).astype(int)).max() / len(k),
             sign_ok=np.mean(np.sign(m[b]) == np.sign(y[b])), nll=-lp[np.arange(len(k)), (k + 5).astype(int)].mean(),
             sure_share=sure.mean(), sure_exact=np.mean((g == k)[sure]) if sure.any() else np.nan)
    return {k: round(float(v), 3) for k, v in q.items()}


class Pictures:
    """Reads only the rows asked for. A memory map would slowly pull the whole file (tens of GB) into RAM."""
    def __init__(self, path):
        m = np.load(path, mmap_mode="r"); self.path, self.at, self.shape, self.dtype = path, m.offset, m.shape[1:], m.dtype; self.n = int(np.prod(self.shape))

    def read(self, row, count):
        return np.fromfile(self.path, self.dtype, count * self.n, offset=self.at + row * self.n * self.dtype.itemsize).reshape(count, *self.shape)


class Clips:
    """Pictures on disk, cut into runs of up to T consecutive pictures without a tracking loss."""
    def __init__(self, paths, seed=0):
        self.W = [Pictures(p + "_w.npy") for p in paths]; self.N = [Pictures(p + "_n.npy") for p in paths]
        z = [np.load(p + "_y.npz") for p in paths]; g = lambda k: np.concatenate([q[k] for q in z])
        self.y, self.ep, self.held, self.t, self.seg = g("y"), g("ep"), g("held"), g("t"), g("seg")
        self.file = np.repeat(np.arange(len(z)), [len(q["y"]) for q in z]); self.row = np.concatenate([np.arange(len(q["y"])) for q in z])
        self.x = self.y + np.random.default_rng(seed).normal(0, .008, len(self.y)); self.f = wrap(self.x).astype(np.float32)   # tracker noise
        self.c = add_phase(g("c"), self.f); new = np.ones(len(self.y), bool)
        new[1:] = (np.diff(self.ep) != 0) | (np.diff(self.seg) != 0) | (np.diff(self.t) != 1)
        self.start = np.maximum.accumulate(np.where(new, np.arange(len(new)), 0))      # first picture of each run
        self.age = np.arange(len(new)) - self.start; self.new = new
        self.k = np.clip(np.round(self.y - self.f), -5, 5).astype(np.int64) + 5

    def cut(self, ok, offset=0):
        """Non-overlapping clips as (first, length) over pictures selected by `ok` (whole episodes)."""
        out = []
        b = np.nonzero(self.new)[0]; e = np.append(b[1:], len(self.new))
        for i, j in zip(b, e):
            if not ok[i]: continue
            o = offset % T if j - i > T else 0; p = [i, *range(i + o, j, T)] if o else list(range(i, j, T))
            out += [(s, q - s) for s, q in zip(p, [*p[1:], j])]
        return np.array(out)

    def get(self, clips):
        """Pictures of several clips, concatenated, with their clip number and position."""
        i = np.concatenate([np.arange(s, s + n) for s, n in clips]); cl = np.repeat(np.arange(len(clips)), clips[:, 1])
        load = lambda A: np.concatenate([A[self.file[s]].read(self.row[s], n) for s, n in clips])
        return load(self.W), load(self.N), i, cl, i - np.repeat(clips[:, 0], clips[:, 1])


def forward(net, w, n, c, x, cl, pos, single=False):
    """All pictures of a batch of clips -> grid log-density for each picture, using only earlier ones."""
    z = net.encode(w, n, c)
    if single:
        return net.combine(z[:, None], torch.zeros(len(z), 1, device=z.device))[:, 0]
    B = int(cl.max()) + 1; q = z.new_zeros(B, T, z.shape[1]); q[cl, pos] = z; s = z.new_zeros(B, T)
    d = torch.zeros_like(x); d[1:] = x[1:] - x[:-1]; s[cl, pos] = torch.where(pos > 0, d, 0.).to(s.dtype)
    return net.combine(q, s)[cl, pos]


def batches(D, clips, n=128):
    """Groups of clips holding about n pictures."""
    c = np.cumsum(clips[:, 1]); return np.split(clips, np.nonzero(np.diff(c // n))[0] + 1)


def train(paths, out, exclude_held=False, epochs=8, single=False, dev="cuda", log=print):
    from concurrent.futures import ThreadPoolExecutor
    D = Clips(paths); rng = np.random.default_rng(0); val = np.isin(D.ep, np.unique(D.ep)[::12]); ok = ~D.held if exclude_held else np.ones(len(D.y), bool)
    torch.manual_seed(0); net = TwistNet().to(dev); sg = torch.tensor(SG, dtype=torch.float32, device=dev); va = D.cut(ok & val)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=2e-2); nb = len(batches(D, D.cut(ok & ~val)))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, int(epochs * nb * 1.1) + 50, pct_start=.15); sc = torch.amp.GradScaler(dev); t0 = time.time()
    log(f"{(ok & ~val).sum()} training pictures, {len(np.unique(D.ep[ok & ~val]))} rigs, {nb} batches/epoch", flush=True); G = torch.arange(NG, device=dev); to = lambda a: torch.from_numpy(a).to(dev)
    save = lambda: torch.save({"state": net.state_dict(), "names": NAMES, "kind": "clip", "single": single}, out)
    with ThreadPoolExecutor(6) as ex:
        for e in range(epochs):
            net.train(); cl = D.cut(ok & ~val, int(rng.integers(T))); rng.shuffle(cl); todo = batches(D, cl); q = []; tot = cnt = 0
            while todo or q:
                while todo and len(q) < 12: q.append(ex.submit(D.get, todo.pop()))
                w, n, i, b, p = q.pop(0).result(); b, p = to(b), to(p); y = to(D.k[i]); f = to(D.f[i]); x = to(D.x[i].astype(np.float32))
                w, n, c = augment(to_t(w, dev), to_t(n, dev), to(D.c[i]), b)
                m = (torch.rand(int(b.max()) + 1, device=dev) < .5)[b]; w2, n2, c2 = mirror(w, n, c, sg); M = m[:, None, None, None]
                w, n, c = torch.where(M, w2, w), torch.where(M, n2, n), torch.where(m[:, None], c2, c)
                y, f, x = torch.where(m, 10 - y, y), torch.where(m, -f, f), torch.where(m, -x, x)
                with torch.autocast(dev):
                    o = forward(net, w, n, c, x, b, p, single)
                o = o.float(); g = (f + y - 5) / STEP + NG // 2; soft = torch.exp(-.5 * ((G - g[:, None]) / 1.2) ** 2)
                loss = .5 * F.cross_entropy(at_candidates(o, f), y) + .5 * F.cross_entropy(o, soft / soft.sum(1, keepdim=True))
                opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                sc.step(opt); sc.update(); sch.step(); tot += loss.item(); cnt += 1
            save(); r = TwistReader(net, dev, single); g, j = r.batch(D, va[::3]); log(f"  epoch {e+1}/{epochs} loss {tot/cnt:.3f} {time.time()-t0:.0f}s val {scores(read(g, D.f[j]), D.f[j], D.y[j])}", flush=True)
    r = TwistReader(net, dev, single); g, j = r.batch(D, va, bad=True); net.temp.fill_(fit_temperature(g, D.f[j], D.k[j])); log(f"temperature {net.temp.item():.2f}", flush=True)
    save(); return net


def read(g, f):
    """Grid log-density -> log-probability of each k."""
    return at_candidates(torch.from_numpy(g), torch.from_numpy(f)).log_softmax(1).numpy()


def fit_temperature(g, f, k):
    """How much the stated certainty should be trusted: one factor, fitted on unseen rigs."""
    q = at_candidates(torch.from_numpy(g), torch.from_numpy(f)); k = torch.from_numpy(k); s = np.arange(.3, 2.01, .05)
    return float(s[np.argmin([F.cross_entropy(q * a, k).item() for a in s])])


class TwistReader:
    """Call once per PERIOD with the newest frame. Keeps the last T picture codes; `reset` after a tracking loss."""
    def __init__(self, net, dev=None, single=False):
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu"); self.single = single
        if isinstance(net, str):
            z = torch.load(net, map_location=self.dev, weights_only=True)
            if z["names"] != NAMES or z.get("kind") != "clip":
                raise ValueError("model was trained with a different input format")
            net = TwistNet(); net.load_state_dict(z["state"]); self.single = z["single"]
        self.net = net.to(self.dev).eval(); self.sg = torch.tensor(SG, dtype=torch.float32, device=self.dev); self.reset()

    def reset(self):
        self.z, self.x = [], []

    @torch.no_grad()
    def batch(self, D, clips, bad=False, seed=0):
        """Log-densities and picture indices for stored clips. bad: with the camera faults of `degrade`."""
        out, idx = [], []; to = lambda a: torch.from_numpy(a).to(self.dev); torch.manual_seed(seed)
        for B in batches(D, clips, 192):
            w, n, i, b, p = D.get(B); w, n, c, b, p = to_t(w, self.dev), to_t(n, self.dev), to(D.c[i]).clone(), to(b), to(p); c[:, STIFF] = 0
            if bad: w, n = degrade(w, n, b)
            x = to(D.x[i].astype(np.float32)); w2, n2, c2 = mirror(w, n, c, self.sg)
            g = forward(self.net, w, n, c, x, b, p, self.single) + forward(self.net, w2, n2, c2, -x, b, p, self.single).flip(1)
            out.append((g.float() / 2 * self.net.temp).log_softmax(1).cpu().numpy()); idx.append(i)
        return np.concatenate(out), np.concatenate(idx)

    @torch.no_grad()
    def __call__(self, rgb, cfg, cam, end, heading, history, motor):
        """Returns the log-density of twist on GRID."""
        top = np.array([0, 0, cfg.commutator.z]); w, n = views(rgb, cam, top, end); a, m = history.deltas(); f = wrap(heading - motor)
        c = add_phase(conditions(cfg, cam, end, heading, a, m, know_stiffness=False)[None], np.array([f]))
        w, n, c = to_t(w[None], self.dev), to_t(n[None], self.dev), torch.from_numpy(c).to(self.dev); q = [torch.cat(v) for v in zip((w, n, c), mirror(w, n, c, self.sg))]
        keep = 1 if self.single else T
        self.z = [*self.z, self.net.encode(*q)][-keep:]; self.x = [*self.x, history.a[-1] - history.m[-1]][-keep:]
        d = torch.tensor(np.diff(self.x, prepend=self.x[0]), dtype=torch.float32, device=self.dev)
        g = self.net.combine(torch.stack(self.z, 1), torch.stack([d, -d]))[:, -1].float()
        return ((g[0] + g[1].flip(0)) / 2 * self.net.temp).log_softmax(0).cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("data", nargs="+"); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--exclude-held", action="store_true"); ap.add_argument("--single", action="store_true"); a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); train(a.data, a.out, a.exclude_held, a.epochs, a.single)
