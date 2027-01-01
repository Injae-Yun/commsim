"""Animal heading from the image: body (fur colour) centroid to headstage (green) centroid.

Deliberately simple. To use DeepLabCut or SLEAP, return the same (heading_turns or None).
"""
import numpy as np
import cv2


class HeadingTracker:
    def __init__(self, cfg):
        k = cfg.camera
        self.s = 480 / k.size
        px = 480 / (2 * k.z * np.tan(np.radians(cfg.fov()) / 2))   # pixels per metre on the floor
        L, W = (0.085, 0.030) if cfg.animal.kind == "rat" else (0.040, 0.014)
        self.pixel = None              # headstage position in the full image, from the last call
        self.area = np.pi * L * W * px ** 2

    def __call__(self, rgb):
        self.pixel = None
        im = cv2.resize(rgb, (480, 480), interpolation=cv2.INTER_AREA)
        h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
        fur = ((h < 22) & (s > 75) & (v > 25) & (v < 150)).astype(np.uint8)
        fur = cv2.morphologyEx(fur, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        green = (h > 45) & (h < 100) & (s > 90) & (v > 25)
        n = int(fur.sum())
        if n < 0.35 * self.area or green.sum() < 2:
            return None
        by, bx = np.nonzero(fur)
        gy, gx = np.nonzero(green)
        g = np.array([np.median(gx), np.median(gy)]); b = np.array([bx.mean(), by.mean()])
        d = g - b
        # The axis comes from the body's shape (precise), the direction from the headstage.
        C = np.cov(np.stack([bx, by])); w, V = np.linalg.eigh(C); ax = V[:, 1]
        if w[1] < 2.0 * w[0] or np.hypot(*d) < 0.10 * np.sqrt(self.area):
            return None
        if ax @ d < 0:
            ax = -ax
        if ax @ d < 0.6 * np.hypot(*d):
            return None
        self.pixel = (g + 0.5) / self.s
        return float(np.arctan2(-ax[1], ax[0]) / (2 * np.pi))
