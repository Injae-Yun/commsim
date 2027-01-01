"""Turns any camera view into the same two pictures, in metres instead of pixels.

Both are centred on the animal's connector and rotated so that commutator -> animal points right.
wide: +-0.45 m, shows the whole cable.  near: +-0.20 m, shows the slack loop in detail.
Camera position, field of view and resolution are removed here, so one model can serve many rigs.
"""
import numpy as np
import cv2

WIDE, NEAR = (224, 0.45), (160, 0.20)      # pixels, half-width in metres


class CameraModel:
    def __init__(self, cam, fov_deg):
        self.p = np.array([cam.x, cam.y, cam.z]); self.size = cam.size
        fw = np.array([cam.look_x - cam.x, cam.look_y - cam.y, -cam.z]); fw /= np.linalg.norm(fw)
        rt = np.cross(fw, [0, 1.0, 0]); rt /= np.linalg.norm(rt)
        self.R = np.stack([rt, np.cross(rt, fw), fw])      # rows: right, up, forward
        self.f = cam.size / 2 / np.tan(np.radians(fov_deg) / 2)

    def project(self, X):
        q = (np.asarray(X) - self.p) @ self.R.T
        z = np.maximum(q[..., 2], 1e-3)
        return np.stack([self.size / 2 + self.f * q[..., 0] / z, self.size / 2 - self.f * q[..., 1] / z], -1), q[..., 2]

    def on_plane(self, px, z):
        """World point at height z seen at pixel px."""
        d = np.array([(px[0] - self.size / 2) / self.f, -(px[1] - self.size / 2) / self.f, 1.0]) @ self.R
        return self.p + d * (z - self.p[2]) / d[2]


class FisheyeModel:
    """Wall camera: picture radius is proportional to the angle from the optical axis, 90 degrees at the edge."""
    def __init__(self, w, arena):
        a, t = np.radians(w.azimuth_deg), np.radians(w.tilt_deg); R = arena.radius - .001; self.size = w.size
        self.p = np.array([R * np.cos(a), R * np.sin(a), w.z])
        fw = np.array([-np.cos(a) * np.cos(t), -np.sin(a) * np.cos(t), np.sin(t)])
        rt = np.cross(fw, [0, 0, 1.0]); rt /= np.linalg.norm(rt); self.R = np.stack([rt, np.cross(rt, fw), fw])   # right, up, forward

    def project(self, X):
        """Pixel positions and angle from the optical axis (radians, visible up to pi/2)."""
        d = (np.asarray(X) - self.p) @ self.R.T; r = np.hypot(d[..., 0], d[..., 1]); th = np.arctan2(r, d[..., 2])
        k = th / (np.pi / 2) * self.size / 2 / np.maximum(r, 1e-12)
        return np.stack([self.size / 2 + k * d[..., 0], self.size / 2 - k * d[..., 1]], -1), th

    def rays(self):
        """Viewing direction (right, up, forward) of every pixel, and which pixels are inside the circle."""
        v, u = np.mgrid[:self.size, :self.size] + .5; x, y = (u - self.size / 2) / (self.size / 2), (self.size / 2 - v) / (self.size / 2)
        r = np.hypot(x, y); th = r * np.pi / 2; s = np.sin(th) / np.maximum(r, 1e-9)
        return np.stack([x * s, y * s, np.cos(th)], -1), r <= 1


def line_frame(cam, top, end):
    """Horizontal axes of the canonical view: e along the line as seen from above, l to its left."""
    e = end[:2] - top[:2]; n = np.linalg.norm(e)
    if n < 0.03:                       # animal under the commutator: use the camera direction instead
        e = end[:2] - cam.p[:2]; n = np.linalg.norm(e)
        if n < 1e-6:
            e, n = np.array([1.0, 0]), 1.0
    e = np.array([*(e / n), 0]); return e, np.array([-e[1], e[0], 0])


def views(rgb, cam, top, end):
    e, l = line_frame(cam, top, end)
    im = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])       # 4th channel: inside the picture
    out = []
    for n, half in (WIDE, NEAR):
        # A horizontal plane seen by a pinhole camera: four corners define the whole mapping.
        sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float); g = half * sq
        uv, z = cam.project(end + g[:, :1] * e - g[:, 1:] * l)
        if z.min() < 0.05:
            raise ValueError("the camera must be above the animal")
        H = cv2.getPerspectiveTransform(((sq + 1) * n - .5).astype(np.float32), (uv - .5).astype(np.float32))
        w = cv2.warpPerspective(im, H, (2 * n, 2 * n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        out.append(cv2.resize(w, (n, n), interpolation=cv2.INTER_AREA))
    return out


# Condition vector. SIGNED entries change sign when the scene is mirrored left-right.
NAMES = ["round", "width", "thickness", "length", "height", "slack", "reach", "stripe", "rat",
         "log_bend", "log_twist", "log_density", "stiff_known",
         "cam_along", "cam_side", "cam_up", "head_cos", "head_sin",
         "animal_d0.5", "animal_d1", "animal_d2", "motor_d0.5", "motor_d1", "motor_d2", "history_known"]
SIGNED = np.array([n in ("cam_side", "head_sin") or n.startswith(("animal_d", "motor_d")) for n in NAMES])
STIFF = slice(NAMES.index("log_bend"), NAMES.index("stiff_known") + 1)
HIST = slice(NAMES.index("animal_d0.5"), NAMES.index("history_known") + 1)


def conditions(cfg, cam, end, heading, animal_d, motor_d, know_stiffness=True):
    """heading in turns. animal_d / motor_d: turns during the last 0.5, 1, 2 s (animal_d None if tracking broke)."""
    c = cfg.cable; top = np.array([0, 0, cfg.commutator.z]); ribbon = c.section == "ribbon"
    th = c.thickness if ribbon else c.width
    I = c.width * th ** 3 / 12 if ribbon else np.pi * c.width ** 4 / 64
    J = c.width * th ** 3 / 3 if ribbon else np.pi * c.width ** 4 / 32
    e, l = line_frame(cam, top, end); D = np.linalg.norm(end - top); q = cam.p - end
    a = 2 * np.pi * heading; h = np.array([np.cos(a), np.sin(a), 0])
    stiff = [np.log10(c.young * I) + 3.8, np.log10(c.shear * J) + 3.9, np.log10(c.linear_density) + 1.8, 1.0]
    return np.array([float(not ribbon), c.width * 100, th * 300, c.length - 1.5, top[2] - 1.4, (c.length / D - 1) * 10,
                     np.linalg.norm(end[:2]) * 3, float(c.marker == "stripe"), float(cfg.animal.kind == "rat"),
                     *(stiff if know_stiffness else [0.0] * 4),
                     q @ e * 3, q @ l * 3, q[2] - 1.3, h @ e, h @ l,
                     *(animal_d if animal_d is not None else [0.0] * 3), *motor_d, float(animal_d is not None)], np.float32)


class History:
    """Recent animal and motor rotation. A tracking gap makes the animal part unknown for 2 s."""
    def __init__(self, fps):
        self.n = [round(fps * t) for t in (0.5, 1, 2)]; self.a, self.m = [0.0], [0.0]; self.since = 10 ** 6; self.last = 0.0

    def push(self, heading, motor):
        if heading is None:
            self.since = 0; self.a.append(self.a[-1])
        else:
            self.a.append(self.a[-1] + (heading - self.last + .5) % 1.0 - .5); self.last = heading; self.since += 1
        self.m.append(motor)
        del self.a[:-self.n[-1] - 1], self.m[:-self.n[-1] - 1]

    def deltas(self):
        d = lambda x: [x[-1] - x[max(0, len(x) - 1 - n)] for n in self.n]
        return (d(self.a) if self.since > self.n[-1] else None), d(self.m)
