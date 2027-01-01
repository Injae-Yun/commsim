"""Full test: wall camera pictures -> cable finder -> twist reader, compared with ideal outlines and with no cameras.

python -m commsim.pictures_to_twist configs/round3.yaml --finder models/finder.pt --reader models/outline_held.pt
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from .finder import SIZE, outline
from .outline import N, T, Shapes, forward
from .shape_data import rig_vector, shapes
from .vision import at_candidates, scores


def film(a):
    """One rig: the same states as shape_data, plus the wall camera pictures."""
    cfg, seed, seconds = a
    from .general_data import with_memory
    from .physics import CableSim
    from .render import TopCamera
    cv2.setNumThreads(1); rng = np.random.default_rng(seed); cfg = replace(cfg, cable=with_memory(cfg.cable, rng), animal=replace(cfg.animal, jump_rate=4.0)); sim = CableSim(cfg); rc = TopCamera(sim); out = []
    for v in shapes(sim, cfg, rng, seconds):
        if v: out.append((*v, [cv2.imencode(".jpg", cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1], [1, 92])[1] for im in rc.wall_frames()]))
    rc.close(); return seed, rig_vector(cfg), out


def directions(p, R):
    """Pixels of a 640 fisheye picture -> unit viewing directions in the world. p (..., 2), R rows right, up, forward."""
    x, y = p[..., 0] / (SIZE / 2) - 1, 1 - p[..., 1] / (SIZE / 2); r = (x * x + y * y).sqrt().clamp(min=1e-6); th = r * np.pi / 2
    return torch.stack([x / r * th.sin(), y / r * th.sin(), th.cos()], -1) @ R


def measured(o, R):
    """Finder output of one picture -> what the twist reader expects (N, 5), and whether the cable was found.
    The curve is accurate but its points are unevenly placed, so they are spaced again by length."""
    p = outline(o); k = p[:, 3] > 0
    if k.sum() < 8: return o.new_zeros(N, 5), False
    p = p[k]; q = directions(p[:, :2], R); t = F.normalize(torch.gradient(p[:, :2], dim=0)[0], dim=1); side = torch.stack([-t[:, 1], t[:, 0]], 1) * p[:, 2:3] / 2
    w = (directions(p[:, :2] + side, R) - directions(p[:, :2] - side, R)).norm(dim=1); s = torch.cat([q.new_zeros(1), (q[1:] - q[:-1]).norm(dim=1).cumsum(0)]) + torch.arange(len(q), device=q.device) * 1e-6
    x = torch.linspace(0, 1, N, device=q.device) * s[-1]; i = torch.searchsorted(s, x).clamp(1, len(s) - 1); f = ((x - s[i - 1]) / (s[i] - s[i - 1])).clamp(0, 1)[:, None]
    v = torch.cat([q, w[:, None] * 20], 1); v = v[i - 1] * (1 - f) + v[i] * f; return torch.cat([F.normalize(v[:, :3], dim=1), v[:, 3:], torch.ones_like(f)], 1), True


@torch.no_grad()
def run(cfg, finder, reader, rigs=24, seconds=18, workers=6, dev="cuda", seed0=970000, spoiled=False, keep="data/_film"):
    from . import finder as fm, outline as ol
    from .geometry import FisheyeModel
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex: V = [r for r in ex.map(film, [(cfg, seed0 + i, seconds) for i in range(rigs)]) if r[2]]
    c = lambda j: np.concatenate([np.array([s[j] for s in r[2]]) for r in V]); n = [len(r[2]) for r in V]; jpg = [s[5] for r in V for s in r[2]]
    np.savez(keep + ".npz", ep=np.repeat([r[0] for r in V], n), held=np.zeros(sum(n), bool), rig=np.repeat(np.array([r[1] for r in V]), n, 0), P=c(0), M=c(1), S=c(2), t=c(3), seg=c(4))
    D = Shapes([keep], dev); os.remove(keep + ".npz"); net, rd = fm.load(finder), ol.load(reader); R = [torch.tensor(FisheyeModel(w, cfg.arena).R, dtype=torch.float32, device=dev) for w in cfg.wall_cameras[:2]]
    O = torch.zeros(len(jpg), 2, N, 5, device=dev); ok = torch.zeros(len(jpg), 2, dtype=torch.bool, device=dev); torch.manual_seed(0)
    for i in range(0, len(jpg), 8):
        x = torch.from_numpy(np.stack([cv2.imdecode(b, 1)[..., ::-1].copy() for q in jpg[i:i + 8] for b in q])).to(dev).permute(0, 3, 1, 2).float() / 255; x = fm.spoil(x) if spoiled else x
        with torch.autocast(dev): o = net(x)
        for j, k in enumerate(o.float()): O[i + j // 2, j % 2], ok[i + j // 2, j % 2] = measured(k, R[j % 2])
    last = torch.tensor(np.nonzero(D.age >= T - 1)[0], device=dev); res = {}
    for name in ("no cameras", "ideal outlines", "from pictures"):
        L, Fr, Y = [], [], []; torch.manual_seed(0); gen = torch.Generator(dev).manual_seed(0)
        for j in last.split(256):
            q, x, y = D.clips(j, "none" if name == "no cameras" else "walls", gen); m = (j[:, None] - torch.arange(T - 1, -1, -1, device=dev)).reshape(-1)
            if name == "from pictures": q[0] = torch.cat([q[0][:, :1], O[m]], 1); q[1] = torch.cat([q[1][:, :1], ok[m]], 1)
            g = forward(rd, q, x, True)[:, -1] * rd.temp; f = q[-1].view(len(j), T)[:, -1]; L.append(at_candidates(g, f).log_softmax(1)); Fr.append(f); Y.append(y.view(len(j), T)[:, -1])
        res[name] = scores(*[torch.cat(v).cpu().numpy() for v in (L, Fr, Y)])
    print(f"{cfg.cable.section}{' spoiled' if spoiled else ''}: {len(last)} clips, {len(V)} rigs, cable found in {ok.float().mean().item():.2f} of pictures, {time.time()-t0:.0f}s")
    for k, s in res.items(): print(f"  {k:15s} exact {s['exact']:.3f} within1 {s['within1']:.3f} sign {s['sign_ok']:.3f} | sure {s['sure_share']:.2f}, then right {s['sure_exact']:.3f}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config", nargs="+"); ap.add_argument("--finder", default="models/finder.pt"); ap.add_argument("--reader", default="models/outline_held.pt"); ap.add_argument("--rigs", type=int, default=24); ap.add_argument("--spoiled", action="store_true"); a = ap.parse_args()
    from .config import load
    for c in a.config: run(load(c), a.finder, a.reader, a.rigs, spoiled=a.spoiled)
