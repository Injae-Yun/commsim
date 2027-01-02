"""Closed-loop simulation: image -> twist estimate -> commutator motor -> cable -> next image.

python -m commsim.run configs/round3.yaml --method fusion --seconds 120 --video out/demo.mp4
The controller sees only images and the motor encoder. True twist is used for scoring only.
"""
import argparse, json, os
from collections import deque
import numpy as np
import cv2
from .config import PRESETS, Config, load
from .physics import CableSim
from .render import TopCamera
from .animal import AnimalMotion
from .tracker import HeadingTracker
from .estimator import GRID, TwistFilter, DeadReckoning, Motor
from .geometry import CameraModel, History
from .calibrate import Calibrator

PERIOD = 0.2                                 # seconds between pictures given to the reader (vision.PERIOD)

METHODS = ["fusion", "fusion-nocal", "heading", "off"]


def overlay(im, hist, method, blind, conf, com):
    im = cv2.resize(im[..., ::-1], (720, 720), interpolation=cv2.INTER_AREA); S = 720; T = np.array([h[:3] for h in hist[-900:]])
    def txt(s, y, c=(255, 255, 255)):
        cv2.putText(im, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(im, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .5, c, 1, cv2.LINE_AA)
    txt(f"{method}   t={T[-1,0]:6.1f}s", 20); txt(f"true twist  {T[-1,1]:+5.2f} turns", 40, (120, 255, 120))
    txt(f"estimate    {T[-1,2]:+5.2f} turns  conf {conf:.2f}", 60, (80, 200, 255)); txt(f"commutator  {com:+5.2f} turns", 80)
    if blind: txt("TRACKING LOST (jump)", 100, (80, 80, 255))
    h = 112; y0 = S - h; im[y0:] = im[y0:] // 4; x = ((T[:, 0] - T[-1, 0] + 30) / 30 * (S - 1)).astype(int)
    Y = lambda v: (y0 + h / 2 - np.clip(v, -3, 3) * h / 6.4).astype(int)
    cv2.line(im, (0, y0 + h // 2), (S, y0 + h // 2), (120, 120, 120), 1)
    cv2.polylines(im, [np.stack([x, Y(T[:, 1])], 1)], False, (120, 255, 120), 2, cv2.LINE_AA)
    cv2.polylines(im, [np.stack([x, Y(T[:, 2])], 1)], False, (80, 200, 255), 1, cv2.LINE_AA)
    return im


def run(cfg, method="fusion", reader=None, seconds=120, video=None, start_twist=0.0):
    """fusion: heading + cable image + self-calibration. heading: accumulated rotation only.
    start_twist: twist already in the cable at the start, unknown to the controller."""
    cfg.validate(); fps = cfg.camera.fps; dt = 1 / fps; fuse = method.startswith("fusion")
    if fuse and reader is None:
        raise ValueError(f"method {method!r} needs a trained twist reader")
    sim = CableSim(cfg); rc = TopCamera(sim); an = AnimalMotion(cfg); tr = HeadingTracker(cfg); cam = CameraModel(cfg.camera, cfg.fov())
    est = TwistFilter(fps) if fuse else DeadReckoning(); hist = History(fps); motor = Motor(cfg)
    every = max(1, round(fps * PERIOD)) if fuse else 1; cal = Calibrator() if method == "fusion" else None
    if fuse: reader.reset()
    if start_twist:      # wound up beforehand through the (integer) animal side
        sim.advance(abs(start_twist), sim.pos, start_twist, 0.0)
        if fuse: est._spread(2.0)
    delay = deque([0.0] * max(1, round(cfg.commutator.latency * fps))); com = 0.0; log, vw = [], None
    for i in range(int(seconds * fps)):
        pos, yaw, blind = an.step(dt); yaw += start_twist
        sim.advance(dt, pos, yaw, com)
        rgb = rc.frame(); head = None if blind else tr(rgb); hist.push(head, com); z = None
        if fuse and head is None: reader.reset()
        if fuse and head is not None and i % every == 0:
            end = cam.on_plane(tr.pixel, sim.dim[4])
            if getattr(reader, "needs_walls", False):
                z = reader(rgb, cfg, cam, end, head, hist, com, walls=rc.wall_frames())
            else:
                z = reader(rgb, cfg, cam, end, head, hist, com)
        e = est.update(head, com, cal(z) if cal and z is not None else z, every * dt); conf = est.confidence
        if cal and z is not None:
            cal.add(z, e, conf)
        if method != "off":      # act on what will remain after commands already on their way
            delay.append(motor.step(e + com - motor.pos, conf, dt))
        log.append((i * dt, sim.twist, e, conf, com, float(blind), GRID[z.argmax()] if z is not None else np.nan))
        if video:
            if vw is None:
                os.makedirs(os.path.dirname(video) or ".", exist_ok=True)
                vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (720, 720))
            vw.write(overlay(rgb, log, method, blind, conf, com))
        if method != "off":
            com = delay.popleft()
    if vw: vw.release()
    link = abs(sim.internal_link() - sim.twist); rc.close(); L = np.array(log); a = np.abs(L[:, 1]); err = np.abs(L[:, 2] - L[:, 1])
    return dict(jumps=an.jumps, twist_mean=a.mean(), twist_p95=np.quantile(a, .95), twist_max=a.max(), twist_end=a[-1],
                over1=np.mean(a > 1), est_ok=np.mean(err < .5), wrong_sure=np.mean((err > .5) & (L[:, 3] > .9)),
                link_error=link, motor_travel=np.abs(np.diff(L[:, 4])).sum()), L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--method", default="fusion", choices=METHODS)
    ap.add_argument("--seconds", type=float, default=120); ap.add_argument("--video"); ap.add_argument("--seed", type=int)
    ap.add_argument("--model", default="models/outline4_ft.pt"); ap.add_argument("--finder", default="models/finder2.pt")
    ap.add_argument("--cameras", default="all", choices=["all", "walls", "top"]); ap.add_argument("--start-twist", type=int, default=0)
    ap.add_argument("--memory", action="store_true", help="add random lasting bends and leftover twist"); a = ap.parse_args()
    cfg = Config(cable=PRESETS[a.config]) if a.config in PRESETS else load(a.config)
    if a.seed is not None: cfg.animal.seed = a.seed
    if a.memory:
        from dataclasses import replace
        from .general_data import with_memory
        cfg = replace(cfg, cable=with_memory(cfg.cable, np.random.default_rng(cfg.animal.seed)))
    reader = None
    if a.method.startswith("fusion"):
        import torch
        kind = torch.load(a.model, map_location="cpu", weights_only=True).get("kind")
        if kind == "outline":
            from .pictures_to_twist import OutlineReader
            reader = OutlineReader(a.finder, a.model, a.cameras)
        else:
            from .vision import TwistReader
            reader = TwistReader(a.model)
    m, _ = run(cfg, a.method, reader, a.seconds, a.video, a.start_twist)
    print(json.dumps({k: round(float(v), 3) for k, v in m.items()}, indent=1))
