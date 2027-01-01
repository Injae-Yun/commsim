"""Images of one exact rig, for testing the general model and for the rig-specific comparison model.
python -m commsim.target_data configs/round3.yaml"""
import argparse, os
from .config import load
from .general_data import generate

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--episodes", type=int, default=70)
    ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    cfg = load(a.config); cfg.animal.jump_rate = 8.0
    generate("data/clip_" + os.path.splitext(os.path.basename(a.config))[0], a.episodes, 20, a.workers, 900000, fixed=cfg)
