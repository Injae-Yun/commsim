"""Training data over broad ranges of cables, cameras and arenas. python -m commsim.general_data

Each episode is a different rig. Twist comes from both the animal turning and the motor turning.
Half of the episodes use the real motor controller, often with a wrong whole-turn belief, so the
data contains what closed-loop feedback produces, including a motor that winds the cable up.
"""
import argparse, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import numpy as np
import cv2
from .config import Config, Cable, Camera, Arena, Commutator, Animal
from .geometry import CameraModel, History, views, conditions

RANGES = dict(round_diameter=(.0015, .006), ribbon_width=(.006, .025), ribbon_thickness=(.0005, .0015),
              height=(1.0, 1.8), arena_radius=(.20, .50), extra_length=(1.012, 1.10), camera_offset=(.05, .50),
              camera_height=(-.10, .60))
EVERY = 6                                  # one stored picture per 0.2 s


def held_out(c):
    """Cables near the two target cables are never used in the generalisation experiment."""
    return (2.5e-3 <= c.width <= 3.5e-3) if c.section == "round" else (.017 <= c.width <= .023)


def with_memory(cable, rng):
    """Lasting bends (coil radius down to 0.1 m) and leftover twist, as in a used cable. Never told to the reader."""
    if rng.random() < .25:
        return cable
    return replace(cable, set_curvature=float(rng.uniform(0, 10)), set_twist=float(rng.normal(0, .5)), set_seed=int(rng.integers(1 << 30)))


def random_rig(rng):
    u = lambda k: float(rng.uniform(*RANGES[k])); lg = lambda s: float(np.exp(rng.uniform(-np.log(s), np.log(s))))
    grey = rng.uniform(.03, .95); col = tuple(np.clip(grey + rng.normal(0, .04, 3), 0, 1))
    mk = "stripe" if rng.random() < .25 else "none"
    mc = [(.85, .08, .08), (.1, .2, .85), (.95, .95, .95), (.9, .8, .1)][rng.integers(4)]
    H, R = u("height"), u("arena_radius"); L = float(np.hypot(R, H)) * u("extra_length")
    tau = float(np.exp(rng.uniform(np.log(.3), np.log(1.5))))
    st = float(np.exp(rng.uniform(np.log(.4), np.log(8))))           # real cables of one size differ this much or more
    if rng.random() < .5:
        d = u("round_diameter")
        cable = Cable("round", d, d, L, settle_time=tau, linear_density= 1700 * np.pi * d * d / 4 * lg(1.5), young=3.8e7 * st, shear=1.3e7 * st * lg(1.5),
                      nodes=76, color=col, marker=mk, marker_color=mc)
    else:
        w, t = u("ribbon_width"), u("ribbon_thickness")
        cable = Cable("ribbon", w, t, L, settle_time=tau, linear_density= 1250 * w * t * lg(1.5), young=5e7 * st, shear=1.7e7 * st * lg(1.5),
                      nodes=76, color=col, marker=mk, marker_color=mc)
    o, a = u("camera_offset"), rng.uniform(0, 2 * np.pi)
    x, y = float(o * np.cos(a)), float(o * np.sin(a)); aim = rng.uniform(0, 1)
    cam = Camera(x, y, H + u("camera_height"), x * aim, y * aim)
    fl = rng.uniform(.08, .97)
    cfg = Config(with_memory(cable, rng), cam, Arena(R, .4, tuple(np.clip(fl + rng.normal(0, .03, 3), 0, 1))),
                 Commutator(H, latency=float(rng.uniform(.03, .15))),
                 Animal(str(rng.choice(["rat", "rat", "mouse"])) if R > .28 else "mouse", jump_rate=8.0,
                        turn_bias=float(rng.normal(0, .15))))
    return cfg


def episode(a):
    seed, seconds, span, fixed = a
    from .physics import CableSim
    from .render import TopCamera
    from .animal import AnimalMotion
    from .estimator import Motor
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed); cfg = replace(fixed, cable=with_memory(fixed.cable, rng)) if fixed else random_rig(rng)
    try:
        sim = CableSim(cfg)
    except ValueError:
        return None
    rc = TopCamera(sim); an = AnimalMotion(cfg, rng); dt = 1 / 30
    sim.m.light_dir[0] = [rng.uniform(-.5, .5), rng.uniform(-.5, .5), -1]
    sim.m.light_dir[0] /= np.linalg.norm(sim.m.light_dir[0]); sim.m.light_castshadow[0] = rng.random() < .6
    cam = CameraModel(cfg.camera, cfg.fov()); top = np.array([0, 0, cfg.commutator.z]); hist = History(30)
    closed = rng.random() < .5; motor = Motor(cfg); wrong = 0.0
    W, N, C, Y, T, S = [], [], [], [], [], []; seg = 0
    com = goal = hold = 0.0; rate = 1.0; dropped = 0
    for i in range(int(seconds * 30)):
        t = i * dt; pos, yaw, blind = an.step(dt)
        if t >= hold:
            hold = t + rng.uniform(1.5, 5); rate = rng.uniform(.3, 1.5)
            goal = rng.uniform(-1.5, 1.5) if rng.random() < .25 else rng.uniform(-span, span)
            wrong = float(np.clip(rng.integers(-3, 4) if rng.random() < .6 else 0, -span, span))
        if closed:
            com = motor.step(yaw - com + wrong, 1.0, dt)
        else:
            com += np.clip((yaw - goal) - com, -rate * dt, rate * dt)
        hist.push(None if blind else yaw + rng.normal(0, .004), com)
        sim.advance(dt, pos, yaw, com)
        seg += blind                       # a clip never spans a tracking loss
        if i < 30 or i % EVERY or blind or abs(sim.twist) > span + 1:
            continue
        if abs(sim.internal_link() - sim.twist) > .5:
            dropped += 1; continue
        end = pos + np.array([*rng.normal(0, .005, 2), rng.normal(0, .005)])      # tracker error
        w, n = views(rc.frame(), cam, top, end); ad, md = hist.deltas()
        W.append(w); N.append(n); Y.append(sim.twist); T.append(i // EVERY); S.append(seg)
        C.append(conditions(cfg, cam, end, yaw + rng.normal(0, .01), ad, md))
    rc.close()
    if not Y:
        return None
    return seed, held_out(cfg.cable), np.array(W), np.array(N), np.array(C), np.array(Y, np.float32), np.array(T), np.array(S), dropped


def generate(out, n, seconds, workers, seed0, fixed=None, span=5.0):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True); cap = int(n * seconds * 30 / EVERY)
    from .geometry import WIDE, NEAR
    w = np.lib.format.open_memmap(out + "_w.npy", "w+", np.uint8, (cap, WIDE[0], WIDE[0], 4))
    q = np.lib.format.open_memmap(out + "_n.npy", "w+", np.uint8, (cap, NEAR[0], NEAR[0], 4))
    C, Y, E, H, T, S = [], [], [], [], [], []; k = bad = drop = 0; t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(episode, (seed0 + i, seconds, span, fixed)) for i in range(n)]):
            try:
                r = f.result()
            except Exception as e:
                print("episode failed:", repr(e)[:200], flush=True); r = None
            if r is None:
                bad += 1; continue
            s, h, a, b, c, y, t, g, d = r; m = len(y); w[k:k + m] = a; q[k:k + m] = b; k += m; drop += d
            C.append(c); Y.append(y); E.append(np.full(m, s)); H.append(np.full(m, h)); T.append(t); S.append(g)
    w.flush(); q.flush()
    np.savez(out + "_y.npz", c=np.concatenate(C), y=np.concatenate(Y), ep=np.concatenate(E), held=np.concatenate(H),
             t=np.concatenate(T), seg=np.concatenate(S))
    print(f"{out}: {k} images, {n-bad}/{n} rigs, {drop} dropped for self-crossing, held-out share "
          f"{np.concatenate(H).mean():.2f}, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/general"); ap.add_argument("--rigs", type=int, default=1000)
    ap.add_argument("--seconds", type=float, default=20); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seed", type=int, default=50000)
    a = ap.parse_args(); generate(a.out, a.rigs, a.seconds, a.workers, a.seed)
