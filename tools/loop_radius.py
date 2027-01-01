"""Which bending stiffness makes the simulated cable loop as tightly near the head as a real one?

python tools/loop_radius.py configs/round3.yaml
Reports the smallest radius of curvature over 10 cm of cable, in the 50 cm next to the animal, seen from above.
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from commsim.animal import AnimalMotion
from commsim.config import load
from commsim.general_data import with_memory
from commsim.physics import CableSim


def run(a):
    path, ei, seed = a; cfg = load(path); rng = np.random.default_rng(seed); c = with_memory(cfg.cable, rng); g = ei / c.bending_stiffness
    cfg = replace(cfg, cable=replace(c, young=c.young * g, shear=c.shear * g), animal=replace(cfg.animal, kind="mouse", jump_rate=.01)); s = CableSim(cfg); an = AnimalMotion(cfg, rng); off = rng.uniform(-1.5, 1.5); r = []
    for i in range(300):
        p, y, _ = an.step(1 / 30); s.advance(1 / 30, p, y, y - off * min(1, i / 90))
        if i > 100 and i % 15 == 0:
            d = np.diff(s.points()[-26:-2, :2], axis=0); l = np.linalg.norm(d, axis=1); t = d / np.maximum(l, 1e-9)[:, None]; bend = np.arctan2(t[:-1, 0] * t[1:, 1] - t[:-1, 1] * t[1:, 0], (t[:-1] * t[1:]).sum(1))
            one = np.ones(5); r.append(np.min(np.convolve((l[1:] + l[:-1]) / 2, one, "valid") / np.maximum(abs(np.convolve(bend, one, "valid")), 1e-6)))
    return ei, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args(); V = (3.8e-5, 7.5e-5, 1.5e-4, 3e-4, 6e-4, 1.2e-3, 2.4e-3)
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(run, [(a.config, v, s) for v in V for s in range(a.seeds)]))
    for v in V: q = np.concatenate([r for e, r in R if e == v]) * 100; print(f"EI {v:.1e} N m2: loop radius cm, quartiles {np.quantile(q, .25):.1f} {np.quantile(q, .5):.1f} {np.quantile(q, .75):.1f}")
