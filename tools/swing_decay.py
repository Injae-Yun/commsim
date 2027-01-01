"""How fast does a real tether stop swinging? Measured from a top-view recording.

python tools/swing_decay.py VIDEO --strip X0 X1 Y0 Y1 --floor CX CY R [--frames 27000]

strip: picture area where a light cable crosses a darker background. floor: circle containing a dark animal.
Every time the animal stands still for 2.5 s or longer, the cable's speed is averaged per 0.5 s. The decay
v(t) = floor + a * exp(-t / tau) is fitted to the median over these periods.
"""
import argparse
import cv2
import numpy as np
from scipy.optimize import curve_fit


def track(path, strip, floor, frames):
    x0, x1, y0, y1 = strip; c = cv2.VideoCapture(path); fps = c.get(cv2.CAP_PROP_FPS); out = []; inside = None
    while len(out) < frames:
        ok, f = c.read()
        if not ok: break
        g = f.mean(2)
        if inside is None: yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]; inside = (xx - floor[0]) ** 2 + (yy - floor[1]) ** 2 < floor[2] ** 2
        s = g[y0:y1, x0:x1].mean(0); s = np.convolve(s - np.median(s), np.ones(3) / 3, "same"); j = int(s.argmax()); a = max(0, j - 4); w = np.clip(s[a:j + 5], 0, None)
        m = inside & (g < 150); n = m.sum()
        out.append((x0 + (np.arange(a, a + len(w)) * w).sum() / w.sum() if s[j] > 35 else np.nan, xx[m].mean() if n > 60 else np.nan, yy[m].mean() if n > 60 else np.nan))
    return np.array(out), fps


def still_periods(o, fps, limit=12):
    """Periods of at least 2.5 s in which the animal moves slower than `limit` px/s."""
    k = round(fps / 3); v = np.full(len(o), np.nan); v[k:] = np.linalg.norm(o[k:, 1:] - o[:-k, 1:], axis=1) * fps / k; still = v < limit; i = 0
    while i < len(o) - 1:
        if still[i] and not still[max(0, i - 1)]:
            j = i
            while j < len(o) and (still[j] or np.isnan(v[j])): j += 1
            if j - i >= 2.5 * fps and np.isfinite(o[i:j, 0]).mean() > .9: yield i, j
            i = j
        i += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--strip", type=int, nargs=4, required=True); ap.add_argument("--floor", type=int, nargs=3, required=True); ap.add_argument("--frames", type=int, default=27000); a = ap.parse_args()
    o, fps = track(a.video, a.strip, a.floor, a.frames); b = round(fps / 2); E = []
    for i, j in still_periods(o, fps):
        q = o[i:min(j, i + 4 * b * 2), 0]; ok = np.isfinite(q); q = np.convolve(np.interp(np.arange(len(q)), np.nonzero(ok)[0], q[ok]), np.ones(3) / 3, "valid")
        E.append([np.abs(np.diff(q[k * b:(k + 1) * b + 1])).mean() * fps if len(q) > (k + 1) * b else np.nan for k in range(7)])
    E = np.array(E); v = np.nanmedian(E, 0); t = np.arange(7) * .5 + .25; f = lambda t, c, a, tau: c + a * np.exp(-t / tau)
    fit = lambda v: curve_fit(f, t, v, (v[-1], v[0], .7), bounds=([0, 0, .05], [np.inf, np.inf, 10]))[0][2]; rng = np.random.default_rng(0); B = []
    for _ in range(300):
        try: B.append(fit(np.nanmedian(E[rng.integers(len(E), size=len(E))], 0)))
        except Exception: pass
    print(f"{len(E)} still periods, cable speed px/s per 0.5 s: {np.round(v, 1).tolist()}\ntau = {fit(v):.2f} s (bootstrap 16-84%: {np.quantile(B, .16):.2f}-{np.quantile(B, .84):.2f})")
