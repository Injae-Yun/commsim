"""Rendered pictures with the true cable outline, for training the cable finder. python -m commsim.picture_data --out data/pic_a

Every rig has one top camera and two wall fisheyes. Each picture is stored as JPEG with, per cable node: pixel
position, apparent width in pixels, and whether the node is inside the picture and not hidden behind something.
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import numpy as np
import cv2
from .config import WallCamera
from .general_data import random_rig, with_memory, held_out
from .reach import camera_row

SIZE = 640


def visible(sim, origin, P):
    """Nodes with a free line of sight from the camera (the cable itself is ignored)."""
    import mujoco
    out = np.ones(len(P), bool); g = np.zeros(1, np.int32)
    for i, x in enumerate(P):
        v = x - origin; r = np.linalg.norm(v); d = mujoco.mj_ray(sim.m, sim.d, origin + v / r * .012, v / r, None, 1, -1, g); out[i] = d < 0 or d + .012 > r - .006
    return out


def label(sim, cam, P, M, fish):
    c = sim.cfg.cable; uv, z = cam.project(P); inside = (z < np.pi / 2 - .01) if fish else (z > .05)
    inside &= (uv > 0).all(1) & (uv < cam.size).all(1); v = P - cam.p; r = np.linalg.norm(v, axis=1)
    if c.section == "round":
        w = (cam.size / np.pi if fish else cam.f) * c.width / r
    else:
        a, _ = cam.project(P + M * c.width / 2); b, _ = cam.project(P - M * c.width / 2); w = np.linalg.norm(a - b, axis=1)
    k = SIZE / cam.size; return np.column_stack([uv * k, np.where(inside, w * k, 0), inside & visible(sim, cam.p, P)]).astype(np.float32)


def dressed(rng):
    """A random rig with two wall cameras."""
    cfg = random_rig(rng); az = rng.uniform(0, 360); wall = rng.uniform(.3, .55)
    return replace(cfg, arena=replace(cfg.arena, wall_height=wall), wall_cameras=tuple(WallCamera(az + 90 * i + rng.uniform(-30, 30), float(wall - rng.uniform(.01, .08)), float(rng.uniform(-35, 10))) for i in range(2)))


def light(m, rng):
    m.light_dir[0] = [rng.uniform(-.6, .6), rng.uniform(-.6, .6), -1]; m.light_dir[0] /= np.linalg.norm(m.light_dir[0]); m.light_castshadow[0] = rng.random() < .6
    wallc = np.clip(rng.uniform(.05, .95) + rng.normal(0, .03, 3), 0, 1); m.geom_rgba[np.isclose(m.geom_rgba[:, :3], .72).all(1), :3] = wallc


def episode(a):
    seed, shots, fixed = a
    from .physics import CableSim
    from .render import TopCamera
    from .animal import AnimalMotion
    from .geometry import CameraModel, FisheyeModel
    cv2.setNumThreads(1); rng = np.random.default_rng(seed)
    cfg = replace(fixed, cable=with_memory(fixed.cable, rng)) if fixed else dressed(rng)
    try:
        sim = CableSim(cfg)
    except ValueError:
        return None
    rc = TopCamera(sim); an = AnimalMotion(cfg, rng); cams = [CameraModel(cfg.camera, cfg.fov())] + [FisheyeModel(w, cfg.arena) for w in cfg.wall_cameras]
    light(sim.m, rng); com = 0.0; out = []
    for k in range(shots):
        goal = rng.uniform(-4, 4); T = rng.uniform(.8, 1.6)
        for _ in range(int(T * 30)):
            pos, yaw, _b = an.step(1 / 30); com += np.clip(yaw - goal - com, -.08, .08); sim.advance(1 / 30, pos, yaw, com)
        P = sim.points(); M = sim.material_frames()[1]; M = np.vstack([M, M[-1:]])
        for j, (im, cam) in enumerate(zip([rc.frame(), *rc.wall_frames()], cams)):
            ok, b = cv2.imencode(".jpg", cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1], [1, 92]); out.append((b.tobytes(), label(sim, cam, P, M, j > 0), j > 0, camera_row(cam, j > 0), np.float32([*P[0], *P[-1], cfg.cable.length, cfg.arena.radius])))
    rc.close(); return seed, cfg.cable.section == "round", out, held_out(cfg.cable)


def generate(out, n, shots, workers, seed0, fixed=None):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True); t0 = time.time(); J, L, W, E, Q, C, G, H = ([] for _ in range(8))
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(episode, (seed0 + i, shots, fixed)) for i in range(n)]):
            try: r = f.result()
            except Exception as e: print("episode failed:", repr(e)[:200], flush=True); r = None
            if r is None: continue
            for b, l, w, c, g in r[2]: J.append(np.frombuffer(b, np.uint8)); L.append(l); W.append(w); E.append(r[0]); Q.append(r[1]); C.append(c); G.append(g); H.append(r[3])
    np.savez(out + ".npz", jpg=np.concatenate(J), at=np.cumsum([0] + [len(j) for j in J]), nodes=np.array(L), wall=np.array(W), ep=np.array(E), round=np.array(Q), cam=np.array(C), rig=np.array(G), held=np.array(H))
    print(f"{out}: {len(J)} pictures, {len(set(E))} rigs, {sum(len(j) for j in J)/2**30:.2f} GB, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/pic_a"); ap.add_argument("--rigs", type=int, default=1500); ap.add_argument("--shots", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=700000); ap.add_argument("--config"); a = ap.parse_args()
    from .config import load
    generate(a.out, a.rigs, a.shots, a.workers, a.seed, load(a.config) if a.config else None)
