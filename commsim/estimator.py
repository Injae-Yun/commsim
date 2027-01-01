"""Fuses animal heading with cable appearance.

After a tracking loss the heading is visible again, so the only unknown is a whole number of
turns. The filter keeps a probability for every whole-turn offset k:
    twist = unwrapped_heading + k - commutator
Jumps spread the probabilities; the cable image concentrates them again.
"""
import numpy as np

GRID = np.arange(-24, 25) * 0.25            # twist values at which the reader reports its log-density


class TwistFilter:
    def __init__(self, fps, kmax=12, tau=1.0, loss_spread=1.0, leak=0.01):
        self.k = np.arange(-kmax, kmax + 1)
        self.logp = np.where(self.k == 0, 0.0, -30.0)
        self.u, self.last = 0.0, 0.0      # unwrapped heading and last measured heading, turns
        self.lost = 0
        # Neighbouring images are nearly identical: one second of them counts as about one image.
        self.fps, self.tau = fps, tau
        self.loss_spread, self.leak = loss_spread, leak
        self._norm()

    def _norm(self):
        m = self.logp.max()
        p = np.exp(self.logp - m); self.p = p / p.sum(); self.logp = np.log(self.p + 1e-13)

    def _spread(self, sigma):
        d = self.k[:, None] - self.k[None]
        K = np.exp(-0.5 * (d / sigma) ** 2); K /= K.sum(0)
        self.logp = np.log(K @ self.p + 1e-13); self._norm()

    def update(self, heading, commutator, cable=None, dt_image=0.1):
        """heading: turns in any wrap, or None if lost. cable: log-density on GRID, or None."""
        if heading is None:
            self.lost += 1
        else:
            step = (heading - self.last + 0.5) % 1.0 - 0.5
            gap, self.lost = self.lost, 0
            self.u += step; self.last = heading
            if gap >= 0.12 * self.fps or abs(step) > 0.3:
                self._spread(self.loss_spread)
            else:
                e = self.leak / self.fps
                q = self.p * (1 - e); q[1:] += self.p[:-1] * e / 2; q[:-1] += self.p[1:] * e / 2
                self.p = q / q.sum(); self.logp = np.log(self.p + 1e-13)
        if cable is not None and heading is not None:
            q = np.exp(np.interp(self.u + self.k - commutator, GRID, cable)); q /= q.sum()
            # The 3% floor keeps one badly wrong image from dominating.
            self.logp = self.logp + min(1.0, dt_image / self.tau) * np.log(.97 * q + .03 / len(q)); self._norm()
        i = int(np.argmax(self.p))
        self.confidence = float(self.p[i])
        return self.u + self.k[i] - commutator


class DeadReckoning:
    """Baseline used by existing video commutators: accumulate heading changes only."""
    def __init__(self):
        self.u, self.last, self.confidence = 0.0, 0.0, 1.0

    def update(self, heading, commutator, cable=None, dt_image=0.1):
        if heading is not None:
            self.u += (heading - self.last + 0.5) % 1.0 - 0.5
            self.last = heading
        return self.u - commutator


class Motor:
    """Speed- and acceleration-limited commutator. Holds still inside a dead band and when unsure."""
    def __init__(self, cfg, start=0.5, stop=0.05, min_conf=0.7):
        self.c, self.start, self.stop, self.min_conf = cfg.commutator, start, stop, min_conf
        self.pos = self.vel = 0.0
        self.on = False

    def step(self, twist, confidence, dt):
        if confidence < self.min_conf:
            self.on = False
        elif abs(twist) > self.start:
            self.on = True
        elif abs(twist) < self.stop:
            self.on = False
        a = self.c.max_accel
        want = np.sign(twist) * min(self.c.max_speed, np.sqrt(2 * a * 0.7 * abs(twist))) if self.on else 0.0
        self.vel += np.clip(want - self.vel, -a * dt, a * dt)
        self.pos += self.vel * dt
        return self.pos
