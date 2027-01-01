"""What would a torque sensor in the commutator report, compared with the true twist?

python tools/torque_bias.py
The reading is converted to turns with the cable's own torsional stiffness, i.e. assuming perfect calibration.
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from commsim.config import load
from commsim.physics import CableSim

PLACES = [(0, 0), (.18, 0), (0, .18), (-.18, 0), (0, -.18), (.34, 0), (0, .34), (-.34, 0), (0, -.34)]      # m from the axis


def run(a):
    name, curvature, seed, turns = a; cfg = load(os.path.join(ROOT, "configs", name + ".yaml")); cfg = replace(cfg, cable=replace(cfg.cable, set_curvature=curvature, set_seed=seed)); s = CableSim(cfg); c = cfg.cable; r = []
    z = s.dim[4]; p = np.array([0, 0, z]); s.advance(2.0, p, turns, 0)
    for x, y in PLACES:
        s.advance(1.0, np.array([x, y, z]), turns, 0); s.advance(1.5, np.array([x, y, z]), turns, 0); q = []
        for _ in range(10): s.advance(.05, np.array([x, y, z]), turns, 0); q.append(s.torque)
        r.append(np.mean(q) * c.length / (2 * np.pi * c.torsional_stiffness))
    return name, curvature, turns, r


if __name__ == "__main__":
    J = [(n, k, s, t) for n in ("round3", "ribbon20") for k in (0, 5) for s in range(4 if k else 1) for t in (0, 1, 3)]
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(run, J))
    sign = np.sign(np.mean([np.mean(r) for n, k, t, r in R if k == 0 and t == 3]))
    for n in ("round3", "ribbon20"):
        for k in (0, 5):
            for t in (0, 1, 3): q = sign * np.concatenate([r for a, b, c, r in R if (a, b, c) == (n, k, t)]); print(f"{n:9s} lasting bend {k}/m  true {t} turns -> sensor: median {np.median(q):+.2f}, range {q.min():+.2f} .. {q.max():+.2f}")
