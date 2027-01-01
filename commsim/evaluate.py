"""python -m commsim.evaluate images --model A.pt B.pt    reading accuracy on the two target rigs
python -m commsim.evaluate loop         closed-loop comparison with frequent jumps"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np


def images(models):
    """Accuracy on the two target rigs, with clean video and with the camera faults seen in real recordings."""
    from .vision import TwistReader, Clips, scores, read
    for c in ("round3", "ribbon20"):
        D = Clips([f"data/clip_{c}"]); clips = D.cut(np.ones(len(D.y), bool))
        for m in models:
            r = TwistReader(m)
            for bad in (False, True):
                g, i = r.batch(D, clips, bad); q = read(g, D.f[i]); tag = "degraded" if bad else "clean"
                print(f"{c:9s} {os.path.basename(m):14s} {tag:9s}", scores(q, D.f[i], D.y[i]))
                late = D.age[i] % 12 >= 8; s = scores(q[late], D.f[i][late], D.y[i][late])
                print(f"{'':35s}after 1.6 s: exact {s['exact']} sign {s['sign_ok']}", flush=True)


def job(a):
    name, cfg, method, model, seconds = a
    import torch; torch.set_num_threads(1)
    from .run import run
    from .vision import TwistReader
    m, _ = run(cfg, method, TwistReader(model) if method.startswith("fusion") else None, seconds)
    return name, method, {k: float(v) for k, v in m.items()}


def rigs():
    from .config import load, Camera
    a, b = load("configs/round3.yaml"), load("configs/ribbon20.yaml")
    far = Camera(x=-.18, y=.20, z=1.45)
    return {"round3": a, "ribbon20": b, "round3, camera moved": replace(a, camera=far), "ribbon20, camera moved": replace(b, camera=far)}


def loop(model, seeds, seconds, workers):
    J = []
    for n, c in rigs().items():
        for s in range(seeds):
            cfg = replace(c, animal=replace(c.animal, seed=100 + s, jump_rate=6.0))
            J += [(n, cfg, m, model, seconds) for m in ("heading", "fusion-nocal", "fusion")]
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(job, J))
    os.makedirs("out", exist_ok=True); json.dump(R, open("out/loop.json", "w"))
    for n in rigs():
        for m in ("heading", "fusion-nocal", "fusion"):
            r = [x[2] for x in R if x[0] == n and x[1] == m]; f = lambda k: np.mean([q[k] for q in r])
            print(f"{n:23s} {m:13s} jumps {f('jumps'):4.1f} | mean|twist| {f('twist_mean'):.2f} worst-run max {max(q['twist_max'] for q in r):.1f} "
                  f"time>1turn {f('over1')*100:4.0f}% | estimate ok {f('est_ok')*100:4.0f}% sure-but-wrong {f('wrong_sure')*100:4.1f}% "
                  f"| end {f('twist_end'):.2f} link err max {max(q['link_error'] for q in r):.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["images", "loop"]); ap.add_argument("--model", nargs="+", default=["models/general.pt"])
    ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--seconds", type=float, default=120); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); images(a.model) if a.what == "images" else loop(a.model[0], a.seeds, a.seconds, a.workers)
