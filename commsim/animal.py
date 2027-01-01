"""Kinematic animal: exploratory walking, net turning bias, and fast spinning jumps."""
import numpy as np
from .physics import ANIMALS


class AnimalMotion:
    def __init__(self, cfg, rng=None):
        self.a, self.cfg = cfg.animal, cfg
        self.rng = rng or np.random.default_rng(cfg.animal.seed)
        self.scale = 1.0 if self.a.kind == "rat" else 0.5
        L, W, _, _, self.z0 = ANIMALS[self.a.kind]
        self.rmax = cfg.arena.radius - 1.6 * W
        self.xy, self.yaw = np.zeros(2), 0.0     # yaw in turns, continuous
        self.v, self.w, self.t, self.jump = 0.0, 0.0, 0.0, None
        self.blind_until, self.jumps = -1.0, 0
        self.goal_v, self.switch = 0.15, 0.0

    def step(self, dt):
        """Returns connector position, continuous yaw (turns), and whether video tracking is unusable."""
        r = self.rng
        if self.jump is None and r.random() < self.a.jump_rate / 60 * dt:
            T = r.uniform(0.25, 0.45)
            dyaw = r.choice([-1, 1]) * r.uniform(0.3, 1.6)
            target = self.xy + r.normal(0, 0.10, 2) * self.scale
            n = np.linalg.norm(target)
            if n > self.rmax:
                target *= self.rmax / n
            self.jump = (self.t, T, self.xy.copy(), target, self.yaw, dyaw, r.uniform(.06, .16) * self.scale)
            self.blind_until = self.t + max(T, self.a.jump_blackout)
            self.jumps += 1
        self.t += dt
        z = self.z0
        if self.jump:
            t0, T, p0, p1, y0, dy, h = self.jump
            s = min(1.0, (self.t - t0) / T); e = s * s * (3 - 2 * s)
            self.xy, self.yaw, z = p0 + e * (p1 - p0), y0 + e * dy, z + 4 * h * s * (1 - s)
            if s >= 1:
                self.jump, self.v, self.w = None, 0.0, 0.0
        else:
            if self.t > self.switch:
                self.goal_v = self.scale * (0.0 if r.random() < 0.3 else r.uniform(0.08, 0.40))
                self.switch = self.t + r.exponential(1.5) + 0.3
            self.v += (self.goal_v - self.v) * min(1, dt / 0.25)
            self.w += -self.w * dt / 0.5 + 0.45 * np.sqrt(dt) * r.normal()       # turns/s
            w = self.w + self.a.turn_bias * self.v / 1.0 * 6
            th = 2 * np.pi * self.yaw
            d = np.array([np.cos(th), np.sin(th)])
            rad = np.linalg.norm(self.xy)
            if rad > 0.72 * self.rmax and d @ self.xy > 0:   # steer along the wall
                side = np.sign(d[1] * self.xy[0] - d[0] * self.xy[1]) or 1.0
                w += side * 0.9 * (d @ self.xy / rad) * (rad / self.rmax)
            self.yaw += w * dt
            p = self.xy + self.v * dt * d
            n = np.linalg.norm(p)
            self.xy = p * min(1, self.rmax / max(n, 1e-9))
        return np.array([*self.xy, z]), self.yaw, self.t <= self.blind_until
