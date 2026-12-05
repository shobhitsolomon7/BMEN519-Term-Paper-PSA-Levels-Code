"""Goal belief across windows (paper Section IV-B; course Chapter 10, Eqs. 10.2-10.3).

One EMG window is evidence of intent, not the intent. The policies therefore act on a belief over grasps that is
updated every window with Bayes' rule, and not on a single window's decoder output:

    predict   b'(g) = (1 - eps) * b_{t-1}(g) + eps / K        the user may change their mind (goal transition)
    correct   b_t(g) proportional to p_t(g)**beta * b'(g)      p_t = decoder output for window t
    floor     b_t(g) >= floor, then renormalize                limits belief inertia

With equal class priors the LDA output p_t(g) is proportional to the likelihood of the window under grasp g, so
the correction step is the recursive goal update. beta < 1 tempers the evidence, because neighbouring EMG windows
are not independent (it plays the part of the rationality coefficient of the Boltzmann user model). A window
updates the belief only while the user is active: EMG at rest is evidence of no grasp, so the belief only relaxes
toward uniform. The belief starts uniform for every object.
"""
from __future__ import annotations

import numpy as np


class GoalBelief:
    def __init__(self, K: int, beta: float = 0.5, eps: float = 0.05, floor: float = 0.01):
        self.K, self.beta, self.eps, self.floor = int(K), float(beta), float(eps), float(floor)
        self.reset()

    def reset(self):
        self.b = np.full(self.K, 1.0 / self.K)
        return self.b

    def update(self, p: np.ndarray, active: bool = True) -> np.ndarray:
        b = (1.0 - self.eps) * self.b + self.eps / self.K
        if active:
            post = b * np.power(np.clip(np.asarray(p, dtype=float), 1e-12, 1.0), self.beta)
            s = post.sum()
            b = post / s if s > 0 else b
        if self.floor > 0:
            b = np.maximum(b, self.floor)
        self.b = b / b.sum()
        return self.b
