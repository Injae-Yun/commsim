"""Full test: camera pictures -> cable finder -> twist reader, compared with ideal outlines and with no cameras.

python -m commsim.pictures_to_twist configs/round3.yaml --finder models/finder.pt --reader models/outline_held.pt
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import cv2
import torch
from .finder import SIZE, outline
from .reach import camera_row, hints, project, reachable
from .outline import N, T, Shapes, forward
from .shape_data import rig_vector, shapes
from .vision import at_candidates, scores


def film(a):
    """One rig: the same states as shape_data, plus the pictures of the top and both wall cameras."""
    cfg, seed, seconds = a
    from .general_data import with_memory
    from .physics import CableSim
    from .render import TopCamera
    cv2.setNumThreads(1); rng = np.random.default_rng(seed); cfg = replace(cfg, cable=with_memory(cfg.cable, rng), animal=replace(cfg.animal, jump_rate=4.0)); sim = CableSim(cfg); rc = TopCamera(sim); out = []
    for v in shapes(sim, cfg, rng, seconds):
        if v: out.append((*v, [cv2.imencode(".jpg", cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1], [1, 92])[1] for im in (rc.frame(), *rc.wall_frames())]))
    rc.close(); return seed, rig_vector(cfg), out


def directions(p, row):
    """Pixels of a 640 picture -> unit viewing directions in the world. p (..., 2), row as in reach.camera_row."""
    x, y = p[..., 0] - SIZE / 2, SIZE / 2 - p[..., 1]
    if row[12] > 0: d = np.stack([x, y, np.full_like(x, row[12])], -1)
    else: r = np.maximum(np.hypot(x, y), 1e-6); th = r / (SIZE / 2) * np.pi / 2; d = np.stack([x / r * np.sin(th), y / r * np.sin(th), np.cos(th)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True) @ row[3:12].reshape(3, 3)


def measured(o, row, end, half):
    """Finder output of one picture -> what the twist reader expects (N, 5), and whether the cable was found.
    half: view half-angle used by the reader; the outline is cut there."""
    p = outline(o, project(row, end)[0]).astype(float)
    if not p[:, 3].any(): return np.zeros((N, 5), np.float32), False
    q = directions(p[:, :2], row); k = q @ row[9:12] > np.cos(half); p, q = p[k], q[k]
    if k.sum() < 8: return np.zeros((N, 5), np.float32), False
    t = np.gradient(p[:, :2], axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; side = np.column_stack([-t[:, 1], t[:, 0]]) * p[:, 2:3] / 2
    w = np.linalg.norm(directions(p[:, :2] + side, row) - directions(p[:, :2] - side, row), axis=1); s = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()] + np.arange(len(q)) * 1e-6
    v = np.column_stack([np.interp(np.linspace(0, s[-1], N), s, c) for c in (*q.T, w * 20)]); v[:, :3] /= np.linalg.norm(v[:, :3], axis=1, keepdims=True); return np.column_stack([v, np.ones(N)]).astype(np.float32), True


@torch.no_grad()
def run(cfg, finder, reader, rigs=24, seconds=18, workers=6, dev="cuda", seed0=970000, spoiled=False, keep="data/_film"):
    from . import finder as fm, outline as ol
    from .geometry import CameraModel, FisheyeModel
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex: V = [r for r in ex.map(film, [(cfg, seed0 + i, seconds) for i in range(rigs)]) if r[2]]
    c = lambda j: np.concatenate([np.array([s[j] for s in r[2]]) for r in V]); n = [len(r[2]) for r in V]; jpg = [s[5] for r in V for s in r[2]]
    np.savez(keep + ".npz", ep=np.repeat([r[0] for r in V], n), held=np.zeros(sum(n), bool), rig=np.repeat(np.array([r[1] for r in V]), n, 0), P=c(0), M=c(1), S=c(2), t=c(3), seg=c(4))
    D = Shapes([keep], dev); os.remove(keep + ".npz"); net, rd = fm.load(finder), ol.load(reader); rows = [camera_row(CameraModel(cfg.camera, cfg.fov()), False)] + [camera_row(FisheyeModel(w, cfg.arena), True) for w in cfg.wall_cameras[:2]]; top = np.array([0, 0, cfg.commutator.z]); half = [float(ol.camera_set(D.rig[:1], "all")[2][0, 0]), 1.5707, 1.5707]
    O = np.zeros((len(jpg), 3, N, 5), np.float32); ok = np.zeros((len(jpg), 3), bool); torch.manual_seed(0); ends = D.S[:, :3].cpu().numpy() + np.random.default_rng(0).normal(0, .005, (len(jpg), 3))
    def prepare(k): i, j = divmod(k, 3); a, seen = project(rows[j], top); return cv2.imdecode(jpg[i][j], 1)[..., ::-1].copy(), hints(reachable(rows[j], top, ends[i], cfg.cable.length), a if seen else None, project(rows[j], ends[i])[0])
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, 3 * len(jpg), 24):
            k = range(i, min(i + 24, 3 * len(jpg))); x, h = fm.to_input(list(ex.map(prepare, k)), dev); x = fm.spoil(x) if spoiled else x
            with torch.autocast(dev): o = net(x, h)
            for q, r in zip(k, ex.map(lambda a: measured(a[1], rows[a[0] % 3], ends[a[0] // 3], half[a[0] % 3]), zip(k, o.float().cpu()))): O[q // 3, q % 3], ok[q // 3, q % 3] = r
    O, ok = torch.from_numpy(O).to(dev), torch.from_numpy(ok).to(dev)
    last = torch.tensor(np.nonzero(D.age >= T - 1)[0], device=dev); res = {}
    for name, kind, real in (("no cameras", "none", 0), ("ideal, walls", "walls", 0), ("ideal, all", "all", 0), ("pictures, top", "top", 1), ("pictures, walls", "walls", 1), ("pictures, all", "all", 1)):
        L, Fr, Y = [], [], []; torch.manual_seed(0); gen = torch.Generator(dev).manual_seed(0)
        for j in last.split(256):
            q, x, y = D.clips(j, kind, gen); m = (j[:, None] - torch.arange(T - 1, -1, -1, device=dev)).reshape(-1)
            if real: q[0] = O[m]; q[1] = ok[m] & torch.tensor([kind != "walls", kind != "top", kind != "top"], device=dev)
            g = forward(rd, q, x, True)[:, -1] * rd.temp; f = q[-1].view(len(j), T)[:, -1]; L.append(at_candidates(g, f).log_softmax(1)); Fr.append(f); Y.append(y.view(len(j), T)[:, -1])
        res[name] = scores(*[torch.cat(v).cpu().numpy() for v in (L, Fr, Y)])
    print(f"{cfg.cable.section}{' spoiled' if spoiled else ''}: {len(last)} clips, {len(V)} rigs, cable found in {ok.float().mean().item():.2f} of pictures, {time.time()-t0:.0f}s")
    for k, s in res.items(): print(f"  {k:16s} exact {s['exact']:.3f} within1 {s['within1']:.3f} sign {s['sign_ok']:.3f} | sure {s['sure_share']:.2f}, then right {s['sure_exact']:.3f}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config", nargs="+"); ap.add_argument("--finder", default="models/finder.pt"); ap.add_argument("--reader", default="models/outline_held.pt"); ap.add_argument("--rigs", type=int, default=24); ap.add_argument("--spoiled", action="store_true"); a = ap.parse_args()
    from .config import load
    for c in a.config: run(load(c), a.finder, a.reader, a.rigs, spoiled=a.spoiled)
