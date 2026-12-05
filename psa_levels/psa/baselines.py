"""Baselines (paper Section IV-D). Four appear in every comparison.

- user-only     = LevelPolicy(0); identical to L0 by construction
- simple blend  = confidence-weighted blend of the two posteriors (ConfBlend of Zhang et al. 2026) with no
                  agency budget. It runs in the L2 shell (same R1 gate, R3 override, R5 floor, R7 pre-shape,
                  user force and user release), so it differs from L2 ONLY in how the grasp is selected
- autonomy-only = the context makes all four decisions, including initiation (outside the scheme: fails Q0)
- oracle        = knows the true grasp and force, starts in the first window with user activation (it does not
                  know when the user will move) and releases at the first window the task permits; an upper
                  bound for every user-initiated configuration
"""
from __future__ import annotations

import numpy as np

from .interface import A, B, FIRM, LIGHT, U, Decision, Observation, Params
from .policies import LevelPolicy, ali
from .task import HOLD_K


def user_only(params: Params | None = None) -> LevelPolicy:
    return LevelPolicy(0, params)


def conf_blend(p_u: np.ndarray, p_c: np.ndarray) -> np.ndarray:
    """ConfBlend: alpha = c_c / (c_c + c_u);  p = (1 - alpha) p_u + alpha p_c."""
    c_u, c_c = float(np.max(p_u)), float(np.max(p_c))
    alpha = c_c / (c_c + c_u) if (c_c + c_u) > 0 else 0.0
    return (1 - alpha) * p_u + alpha * p_c


class SimpleBlend(LevelPolicy):
    """L2 shell with the feasible set removed: executes the argmax of the confidence-weighted blend."""
    name = "Simple blend"

    def __init__(self, params: Params | None = None):
        super().__init__(2, params)

    def _select(self, obs: Observation, g_u: int, c_u: float):
        g = int(np.argmax(conf_blend(np.asarray(obs.p_u, float), np.asarray(obs.p_c, float))))
        return g, (U if g == g_u else B)


class _Scripted:
    """Minimal open -> grasping -> done state machine for the two baselines that ignore the user."""
    name = "scripted"
    level = -1

    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self.start_trial()

    def start_trial(self):
        self.state, self.grasp, self.force, self.held = "open", None, None, 0

    def end_trial(self):
        pass

    def _choose(self, obs: Observation):
        raise NotImplementedError

    def _start_ok(self, obs: Observation) -> bool:
        raise NotImplementedError

    def _release_ok(self, obs: Observation) -> bool:
        raise NotImplementedError

    def step(self, obs: Observation) -> Decision:
        p_u = np.asarray(obs.p_u, float)
        dec = Decision(level_configured=self.level, level_active=self.level)
        dec.g_u, dec.c_u = int(np.argmax(p_u)), float(p_u.max())
        dec.g_c, dec.c_c = int(np.argmax(obs.p_c)), float(np.max(obs.p_c))
        dec.activation = float(obs.activation)
        dec.p_used_top, dec.g_used_top = dec.c_u, dec.g_u
        if self.state == "open" and self._start_ok(obs):
            self.grasp, self.force = self._choose(obs)
            self.state = "grasping"
            dec.initiate, dec.initiate_tag = True, A
            dec.sel_g_u, dec.sel_ali = dec.g_u, ali(p_u, self.grasp)
        elif self.state == "grasping":
            self.held += 1
            if self._release_ok(obs):
                dec.release, dec.release_tag = True, A
        if self.grasp is not None:
            dec.grasp, dec.grasp_tag = self.grasp, A
            dec.force, dec.force_tag = self.force, A
            dec.ali = ali(p_u, self.grasp)
        if dec.release:
            self.state, self.grasp = "done", None
        return dec


class AutonomyOnly(_Scripted):
    name = "Autonomy-only"
    level = 9

    def _start_ok(self, obs):            # starts on its own once the context is confident; no user activation
        return float(np.max(obs.p_c)) >= self.p.theta_c or obs.window >= 3

    def _choose(self, obs):
        return int(np.argmax(obs.p_c)), (FIRM if obs.p_force_c >= 0.5 else LIGHT)

    def _release_ok(self, obs):
        return bool(obs.release_cue) and self.held >= self.p.k_release


class Oracle(_Scripted):
    name = "Oracle"
    level = 10

    def start_trial(self):
        super().start_trial()
        self.a_prev = 0.0

    def _start_ok(self, obs):            # knows the grasp, not the moment: starts when the user activates
        ok = obs.activation >= self.p.theta_a or self.a_prev >= self.p.theta_a
        self.a_prev = float(obs.activation)
        return ok

    def _choose(self, obs):
        if obs.true_grasp is None:
            raise RuntimeError("Oracle needs Observation.true_grasp / true_force from the adapter")
        return int(obs.true_grasp), obs.true_force

    def _release_ok(self, obs):          # first window the task permits (a stable hold of HOLD_K windows)
        return bool(obs.release_cue) and self.held >= HOLD_K


def make_baseline(name: str, params: Params | None = None):
    return {"User-only": lambda: user_only(params), "Autonomy-only": lambda: AutonomyOnly(params),
            "Oracle": lambda: Oracle(params), "Simple blend": lambda: SimpleBlend(params)}[name]()
