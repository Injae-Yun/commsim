"""Full test: camera pictures -> cable finder -> twist reader, compared with ideal outlines and with no cameras.

python -m commsim.pictures_to_twist configs/round3.yaml --finder models/finder.pt --reader models/outline_held.pt
"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import cv2
import torch
from .finder import SIZE, outline
from .reach import camera_row, hints, project, reachable
from .outline import N, T, Shapes, forward, mirrored
from .shape_data import rig_vector, shapes
from .vision import at_candidates, scores, wrap


def film(a):
    """One rig: the same states as shape_data, plus the pictures of the top and both wall cameras. cfg None: a random rig."""
    cfg, seed, seconds = a
    from .general_data import with_memory, held_out
    from .geometry import CameraModel, FisheyeModel
    from .picture_data import dressed, light
    from .physics import CableSim
    from .render import TopCamera
    cv2.setNumThreads(1); rng = np.random.default_rng(seed); free = cfg is None; cfg = dressed(rng) if free else replace(cfg, cable=with_memory(cfg.cable, rng)); cfg = replace(cfg, animal=replace(cfg.animal, jump_rate=4.0)); out = []
    try: sim = CableSim(cfg)
    except ValueError: return seed, None, [], None, False
    rc = TopCamera(sim); rows = [camera_row(CameraModel(cfg.camera, cfg.fov()), False)] + [camera_row(FisheyeModel(w, cfg.arena), True) for w in cfg.wall_cameras[:2]]
    if free: light(sim.m, rng)
    for v in shapes(sim, cfg, rng, seconds):
        if v: out.append((*v, [cv2.imencode(".jpg", cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1], [1, 92])[1] for im in (rc.frame(), *rc.wall_frames())]))
    rc.close(); return seed, rig_vector(cfg), out, np.array(rows), held_out(cfg.cable)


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
def collect(cfg, finder, rigs, out, seconds=18, workers=6, dev="cuda", seed0=970000, spoiled=0.0):
    """Films rigs, finds the cable in every picture, and stores shapes and found outlines in out.npz. spoiled: share of bad pictures."""
    from . import finder as fm
    with ProcessPoolExecutor(workers) as ex: V = [r for r in ex.map(film, [(cfg, seed0 + i, seconds) for i in range(rigs)]) if r[2]]
    c = lambda j: np.concatenate([np.array([s[j] for s in r[2]]) for r in V]); n = [len(r[2]) for r in V]; jpg = [s[5] for r in V for s in r[2]]; each = lambda k: np.repeat(np.array([r[k] for r in V]), n, 0)
    rows, rig, S = each(3), each(1), c(2); net = fm.load(finder); O = np.zeros((len(jpg), 3, N, 5), np.float32); ok = np.zeros((len(jpg), 3), bool); torch.manual_seed(0); rng = np.random.default_rng(0); ends = S[:, :3] + rng.normal(0, .005, (len(jpg), 3))
    def prepare(k): i, j = divmod(k, 3); w = rows[i, j]; top = np.array([0, 0, rig[i, 4]]); a, seen = project(w, top); return cv2.imdecode(jpg[i][j], 1)[..., ::-1].copy(), hints(reachable(w, top, ends[i], rig[i, 3]), a if seen else None, project(w, ends[i])[0])
    def read(a): i, j = divmod(a[0], 3); w = rows[i, j]; return measured(a[1], w, ends[i], np.arctan(SIZE / 2 / w[12]) if w[12] > 0 else 1.5707)
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, 3 * len(jpg), 24):
            k = range(i, min(i + 24, 3 * len(jpg))); x, h = fm.to_input(list(ex.map(prepare, k)), dev); x = fm.spoil(x) if rng.random() < spoiled else x
            with torch.autocast(dev): o = net(x, h)
            for q, r in zip(k, ex.map(read, zip(k, o.float().cpu()))): O[q // 3, q % 3], ok[q // 3, q % 3] = r
    np.savez(out + ".npz", ep=each(0), held=each(4), rig=rig, P=c(0), M=c(1), S=S, t=c(3), seg=c(4), O=O, ok=ok, centre=rows[:, :, :3].astype(np.float32)); print(f"{out}: {len(V)} rigs, {len(jpg)} moments, cable found in {ok.mean():.2f} of pictures", flush=True)


@torch.no_grad()
def judge(path, reader, dev="cuda"):
    """Compares reading from found outlines, from ideal outlines, and without cameras (rig with the default camera places)."""
    from . import outline as ol
    D = Shapes([path], dev); O, ok, rd, res = D.O, D.ok, ol.load(reader), {}
    last = torch.tensor(np.nonzero(D.age >= T - 1)[0], device=dev); res = {}
    for name, kind, real in (("no cameras", "none", 0), ("ideal, walls", "walls", 0), ("ideal, all", "all", 0), ("pictures, top", "top", 1), ("pictures, walls", "walls", 1), ("pictures, all", "all", 1)):
        L, Fr, Y = [], [], []; torch.manual_seed(0); gen = torch.Generator(dev).manual_seed(0)
        for j in last.split(256):
            q, x, y = D.clips(j, kind, gen); m = (j[:, None] - torch.arange(T - 1, -1, -1, device=dev)).reshape(-1)
            if real: q[0] = O[m]; q[1] = ok[m] & torch.tensor([kind != "walls", kind != "top", kind != "top"], device=dev); q[2] = D.C[m]
            g = forward(rd, q, x, True)[:, -1] * rd.temp; f = q[-1].view(len(j), T)[:, -1]; L.append(at_candidates(g, f).log_softmax(1)); Fr.append(f); Y.append(y.view(len(j), T)[:, -1])
        res[name] = scores(*[torch.cat(v).cpu().numpy() for v in (L, Fr, Y)])
    print(f"{os.path.basename(path)}: {len(last)} clips, {len(np.unique(D.ep))} rigs")
    for k, s in res.items(): print(f"  {k:16s} exact {s['exact']:.3f} within1 {s['within1']:.3f} sign {s['sign_ok']:.3f} | sure {s['sure_share']:.2f}, then right {s['sure_exact']:.3f}", flush=True)
    return res


class OutlineReader:
    """Live twist reader: top + wall camera pictures -> cable finder -> outline twist reader -> log-density on GRID."""
    needs_walls = True

    def __init__(self, finder_path, reader_path, cameras="all", dev=None):
        from . import finder as fm, outline as ol
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.finder = fm.load(finder_path, self.dev); self.reader = ol.load(reader_path, self.dev)
        self.cameras = cameras; self.reset()

    def reset(self):
        self.z, self.x = [], []

    @torch.no_grad()
    def __call__(self, rgb, cfg, cam, end, heading, history, motor, walls=()):
        from . import finder as fm
        from .geometry import FisheyeModel
        rows = [camera_row(cam, False)] + [camera_row(FisheyeModel(w, cfg.arena), True) for w in cfg.wall_cameras[:2]]
        imgs = [rgb, *walls[:2]]; active = [self.cameras != "walls", *(self.cameras != "top" for _ in rows[1:])]
        top = np.array([0, 0, cfg.commutator.z]); use = [j for j, a in enumerate(active) if a]
        prep = []
        for j in use:
            w = rows[j]; a, seen = project(w, top)
            im = cv2.resize(imgs[j], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            prep.append((im, hints(reachable(w, top, end, cfg.cable.length), a if seen else None, project(w, end)[0])))
        O = np.zeros((len(rows), N, 5), np.float32); ok = np.zeros(len(rows), bool)
        if prep:
            x, h = fm.to_input(prep, self.dev)
            with torch.autocast(self.dev): o = self.finder(x, h)
            for j, oj in zip(use, o.float().cpu()):
                w = rows[j]; O[j], ok[j] = measured(oj, w, end, np.arctan(SIZE / 2 / w[12]) if w[12] > 0 else 1.5707)
        to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)
        obs = to(O)[None]; vis = torch.as_tensor(ok, dtype=torch.bool, device=self.dev)[None]
        centre = to(np.array([r[:3] for r in rows]))[None]; rig = to(rig_vector(cfg))[None]
        pos = to(end)[None]; yaw = to([heading]); f = to([wrap(heading - motor)])
        o2, c2, p2, h2, f2 = mirrored(obs, centre, pos, yaw, f)
        z = self.reader.encode(torch.cat([obs, o2]), torch.cat([vis, vis]), torch.cat([centre, c2]),
                               torch.cat([rig, rig]), torch.cat([pos, p2]), torch.cat([yaw, h2]), torch.cat([f, f2]))
        self.z = [*self.z, z][-T:]; self.x = [*self.x, history.a[-1] - history.m[-1]][-T:]
        d = torch.tensor(np.diff(self.x, prepend=self.x[0]), dtype=torch.float32, device=self.dev)
        g = self.reader.combine(torch.stack(self.z, 1), torch.stack([d, -d]))[:, -1].float()
        return ((g[0] + g[1].flip(0)) / 2 * self.reader.temp).log_softmax(0).cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config", nargs="*", help="none: random rigs, stored for training"); ap.add_argument("--finder", default="models/finder2.pt"); ap.add_argument("--reader", default="models/outline_held.pt"); ap.add_argument("--rigs", type=int, default=24)
    ap.add_argument("--out", default="data/film_a"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--seed", type=int, default=1100000); ap.add_argument("--spoiled", action="store_true"); a = ap.parse_args()
    from .config import load
    for c in a.config:
        out = f"data/film_{os.path.splitext(os.path.basename(c))[0]}{'_spoiled' if a.spoiled else ''}"
        if not os.path.exists(out + ".npz"): collect(load(c), a.finder, a.rigs, out, workers=a.workers, spoiled=float(a.spoiled))
        judge(out, a.reader)
    if not a.config: collect(None, a.finder, a.rigs, a.out, workers=a.workers, seed0=a.seed, spoiled=.5)
