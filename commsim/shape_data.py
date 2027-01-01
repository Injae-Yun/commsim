"""Cable shapes over broad ranges of rigs, physics only (no pictures). python -m commsim.shape_data --out data/shape_a

Stored per 0.2 s: the cable's centre line, its wide-side direction, both ends' motion and the true twist.
Cameras are placed later, during training, so one data set serves every camera arrangement.
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import numpy as np
from .general_data import random_rig, with_memory, held_out, EVERY

SPAN, START = 5.0, 3.0                       # turns; seconds to wind up and settle before recording
RIG = ["round", "width", "thickness", "length", "height", "radius", "rat"]


def rig_vector(cfg):
    c = cfg.cable; r = c.section == "round"
    return np.array([r, c.width, c.width if r else c.thickness, c.length, cfg.commutator.z, cfg.arena.radius, cfg.animal.kind == "rat"], np.float32)


def shapes(sim, cfg, rng, seconds):
    """Runs one rig. Yields the state every 0.2 s while tracking works, or None when the cable passed through itself."""
    from .animal import AnimalMotion
    an = AnimalMotion(cfg, rng); dt = 1 / 30; com = goal = hold = 0.0; rate = 1.0; seg = 0
    for i in range(int(seconds * 30)):
        t = i * dt; pos, yaw, blind = an.step(dt)
        # Start anywhere in the range, then change by amounts that do not depend on the present twist.
        # Otherwise the direction of turning alone would reveal the twist, without looking at the cable.
        if t >= hold:
            first = t == 0; goal = rng.uniform(-SPAN, SPAN) if first else float(np.clip(goal + rng.normal(0, 1.2), -SPAN - .4, SPAN + .4))
            hold = t + (START - .5 if first else rng.uniform(.5, 4)); rate = 4.0 if first else rng.uniform(.3, 1.5)
        com += np.clip((yaw - goal) - com, -rate * dt, rate * dt); sim.advance(dt, pos, yaw, com); seg += blind
        if t < START or i % EVERY or blind or abs(sim.twist) > SPAN + .5: continue
        if abs(sim.internal_link() - sim.twist) > .5: yield None; continue
        m = sim.material_frames()[1]
        yield sim.points().astype(np.float32), np.vstack([m, m[-1:]]).astype(np.float16), np.float32([*pos, yaw % 1, sim.twist]), i // EVERY, seg


def episode(a):
    seed, seconds, fixed = a
    from .physics import CableSim
    rng = np.random.default_rng(seed); cfg = replace(fixed, cable=with_memory(fixed.cable, rng)) if fixed else random_rig(rng)
    cfg = replace(cfg, animal=replace(cfg.animal, jump_rate=4.0))
    try:
        sim = CableSim(cfg)
    except ValueError:
        return None
    every = list(shapes(sim, cfg, rng, seconds)); out = [v for v in every if v]
    if not out:
        return None
    P, M, S, T, G = (np.array(v) for v in zip(*out)); return seed, held_out(cfg.cable), rig_vector(cfg), P, M, S, T, G, len(every) - len(out)


def generate(out, n, seconds, workers, seed0, fixed=None):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True); R = []; t0 = time.time(); bad = 0
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(episode, (seed0 + i, seconds, fixed)) for i in range(n)]):
            try:
                r = f.result()
            except Exception as e:
                print("episode failed:", repr(e)[:200], flush=True); r = None
            if r is None: bad += 1
            else: R.append(r)
    n = [len(r[3]) for r in R]; c = lambda i: np.concatenate([r[i] for r in R])
    np.savez(out + ".npz", ep=np.repeat([r[0] for r in R], n), held=np.repeat([r[1] for r in R], n), rig=np.repeat(np.array([r[2] for r in R]), n, 0),
             P=c(3), M=c(4), S=c(5), t=c(6), seg=c(7))
    print(f"{out}: {sum(n)} shapes, {len(R)} rigs, {bad} failed, {sum(r[8] for r in R)} dropped for self-crossing, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/shape_a"); ap.add_argument("--rigs", type=int, default=3000)
    ap.add_argument("--seconds", type=float, default=18); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seed", type=int, default=300000)
    ap.add_argument("--config", help="one exact rig with varying cable memory, for testing"); a = ap.parse_args()
    from .config import load
    generate(a.out, a.rigs, a.seconds, a.workers, a.seed, load(a.config) if a.config else None)
