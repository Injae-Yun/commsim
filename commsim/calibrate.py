"""Adapts the general model to one rig without human labels.

While tracking is unbroken, twist = animal turns - motor turns is known, whoever did the turning.
Those values label the images. Only confident stretches are used, otherwise the system would learn
from its own mistakes. Three numbers are fitted: offset and gain of the twist scale, and how much
the reader's stated certainty should be trusted.
"""
import itertools
import numpy as np
from .estimator import GRID

COMBOS = np.array(list(itertools.product((-.5, -.25, 0, .25, .5), (.7, .85, 1, 1.2, 1.4), (.3, .5, .75, 1, 1.3))))


class Calibrator:
    def __init__(self, every=3, refit=25, keep=600):
        self.every, self.refit, self.keep, self.i = every, refit, keep, 0
        self.L = []                                      # log-likelihood of each sample under each combination
        self.p = np.array([0.0, 1.0, 1.0])
        self.prior = -4 * ((COMBOS[:, 0] / .5) ** 2 + (np.log(COMBOS[:, 1]) / .35) ** 2 + (np.log(COMBOS[:, 2]) / .7) ** 2)

    def add(self, g, twist, confidence):
        self.i += 1
        if confidence < .97 or abs(twist) > 4.5 or self.i % self.every:
            return
        t = twist + np.arange(-4, 5); x = (t[None] - COMBOS[:, :1]) / COMBOS[:, 1:2]
        q = np.interp(x, GRID, g) * COMBOS[:, 2:]; q -= q.max(1, keepdims=True)
        self.L.append(q[:, 4] - np.log(np.exp(q).sum(1))); del self.L[:-self.keep]
        if len(self.L) % self.refit == 0:
            self.p = COMBOS[np.argmax(np.sum(self.L, 0) / 3 + self.prior)]    # /3: samples are correlated

    def __call__(self, g):
        a, b, c = self.p
        return np.interp((GRID - a) / b, GRID, g) * c
