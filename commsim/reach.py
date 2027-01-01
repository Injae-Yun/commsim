"""Automatic region of interest for any calibrated camera.

A cable of length L between two known ends can only be where |X - commutator| + |X - animal| <= L: an ellipsoid.
Its picture is the region to search, also for wall cameras, where no fixed region could be drawn by hand.
For a top camera the arena floor can be used instead (the cable near the commutator is then ignored).
"""
import numpy as np
import cv2

SIZE, OUT = 640, 320                        # picture size, and size of the region map


def camera_row(cam, fish):
    """Position, rotation (right, up, forward) and focal length in 640 px pictures (0 = 180 degree fisheye)."""
    return np.r_[cam.p, cam.R.ravel(), 0 if fish else cam.f * SIZE / cam.size].astype(np.float32)


def rays(row):
    v, u = np.mgrid[:OUT, :OUT] * 2 + 1.; x, y = u - SIZE / 2, SIZE / 2 - v
    if row[12] > 0: d = np.stack([x, y, np.full_like(x, row[12])], -1)
    else: r = np.hypot(x, y) / (SIZE / 2); th = r * np.pi / 2; k = np.sin(th) / np.maximum(r, 1e-6) / (SIZE / 2); d = np.stack([x * k, y * k, np.cos(th)], -1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True) @ row[3:12].reshape(3, 3), (row[12] > 0) | (np.hypot(x, y) < SIZE / 2)


def reachable(row, top, end, length, margin=.03):
    """Pixels whose line of sight passes through the space the cable can reach."""
    d, ok = rays(row); u = end - top; D = np.linalg.norm(u); u = u / D; a = max(length, D) / 2 + margin; b = np.sqrt(max(length ** 2 - D ** 2, 0)) / 2 + margin
    w = lambda v: np.concatenate([(v @ u)[..., None] / a, (v - (v @ u)[..., None] * u) / b], -1); o, q = w(row[:3] - (top + end) / 2), w(d)
    A, B, C = (q * q).sum(-1), q @ o, o @ o - 1; h = B * B - A * C; return ok & (h >= 0) & ((C < 0) | (-B > 0))


def project(row, X):
    """Pixel of a world point and whether the camera faces it."""
    d = (np.asarray(X) - row[:3]) @ row[3:12].reshape(3, 3).T; r = np.hypot(d[0], d[1])
    k = row[12] / d[2] if row[12] > 0 and d[2] > 1e-3 else np.arctan2(r, d[2]) / (np.pi / 2) * SIZE / 2 / max(r, 1e-9); return np.array([SIZE / 2 + k * d[0], SIZE / 2 - k * d[1]]), bool(d[2] > .02 * np.linalg.norm(d))


def floor(row, radius):
    """Arena floor as seen by a top camera."""
    a = np.linspace(0, 2 * np.pi, 72); p = np.array([project(row, (radius * np.cos(t), radius * np.sin(t), 0))[0] for t in a]); m = np.zeros((OUT, OUT), np.uint8)
    cv2.fillPoly(m, [np.int32(p / 2)], 1); return m > 0


def hints(region, top_px, end_px):
    """Extra input channels: region to search, commutator end, animal end. A point that is not in the picture is None."""
    y, x = np.mgrid[:OUT, :OUT]; g = lambda p: np.zeros((OUT, OUT), np.float32) if p is None else np.exp(-.5 * ((x - p[0] / 2) ** 2 + (y - p[1] / 2) ** 2) / 64).astype(np.float32)
    return np.stack([region.astype(np.float32), g(top_px), g(end_px)])
