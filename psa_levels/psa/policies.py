"""Level policies L0-L4 (paper Section III, Tables I-II; Section IV-C, Eqs. 1-3).

Each level is one configuration of the same `LevelPolicy` class: the level number decides who holds
authority at each decision point. The rules live in the shared logic, so every level obeys them identically:

  R1 initiation gate      no grasp start without user activation (all levels)
  R3 override             a sustained, active user objection switches grasp or force to the user's (all levels)
  R4 hold (Eq. 2)         L1 only: wait while committing to g_u costs more than one window of waiting
  R5 force floor          L1 and above: no firm force on an object the context marks fragile, unless R3 fired
  R6 reliability fallback L3/L4 drop to L2 when the context-reliability estimate falls below rho_min
  R7 pre-shape cue        a machine-chosen grasp is shown for one window before it closes
  R8 release              user command at every level; at L4 also autonomous after k held windows with the cue
  R9 adaptation           only a user act raises the level

Usage per object:
    pol.start_trial()
    for obs in windows: dec = pol.step(obs)      # log dec.to_log()
    pol.end_trial()                              # updates rho_hat
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .interface import A, B, FIRM, LIGHT, U, Decision, Observation, Params


def ali(p_u: np.ndarray, g: int) -> float:
    """Agency Loss Index of executing grasp g: max(0, c_u - p_u(g))."""
    return float(max(0.0, p_u.max() - p_u[g]))


def expected_harm(p: np.ndarray, harm: np.ndarray, g: int) -> float:
    """Eq. 1: E[H](g) = sum_k p(k) H(g, k)."""
    return float(harm[g] @ p)


class LevelPolicy:
    NAMES = {0: "L0 Manual", 1: "L1 Guarded", 2: "L2 Bounded selection",
             3: "L3 Supervised selection and force", 4: "L4 Conditional autonomy"}

    def __init__(self, level: int, params: Params | None = None):
        if level not in self.NAMES:
            raise ValueError("level must be 0..4")
        self.level = level                       # configured level
        self.p = params or Params()
        self.active = level                      # active level (may drop under R6; raised only by the user, R9)
        self._ctx_hits = deque(maxlen=self.p.N_rho)
        self.start_trial()

    # ------------------------------------------------------------------ reliability estimate (R6)
    @property
    def rho_hat(self) -> float:
        """Share of the last N objects on which the context's grasp was the grasp kept at release.
        Until N objects have been seen, the missing ones count at the prior (rho_prior)."""
        n, N = len(self._ctx_hits), self.p.N_rho
        return float((sum(self._ctx_hits) + self.p.rho_prior * (N - n)) / N)

    # ------------------------------------------------------------------ trial bookkeeping
    def start_trial(self):
        self.state = "open"          # open -> grasping -> done
        self.grasp = None
        self.grasp_tag = None
        self.force = None
        self.force_tag = None
        self.force_overridden = False
        self.hold_count = 0
        self.preshape_shown = None
        self.preshape_tag = None
        self.sel = None              # (user's top grasp, ALI of the selected grasp) in the selection window
        self.ovr_count = 0
        self.force_ovr_count = 0
        self.held_windows = 0
        self.prev_activation = 0.0
        self.g_c_at_start = None
        self.final_grasp = None

    def end_trial(self):
        """R6 bookkeeping: was the context's top grasp the grasp kept at release? An object that was closed on
        but never released counts as a miss."""
        if self.g_c_at_start is not None:
            self._ctx_hits.append(1.0 if self.g_c_at_start == self.final_grasp else 0.0)

    # ------------------------------------------------------------------ level handling (R6, R9)
    def _update_active_level(self, obs: Observation, dec: Decision):
        if obs.user_set_level is not None:                     # R9: only a user act may raise
            new = int(min(obs.user_set_level, self.level))
            if new != self.active:
                self.active = new
                dec.level_change, dec.level_change_cue, dec.level_change_by_user = new, True, True
        if self.active >= 3 and self.rho_hat < self.p.rho_min:  # R6: outside the design domain
            self.active = 2
            dec.level_change, dec.level_change_cue = 2, True

    # ------------------------------------------------------------------ selection by level (Table I)
    def _feasible(self, p_u: np.ndarray, c_u: float) -> np.ndarray:
        return np.flatnonzero(p_u >= c_u - self.p.tau)               # Eq. 3: user-feasible set

    def _select(self, obs: Observation, g_u: int, c_u: float):
        """Return (grasp, tag) the active level would execute at closure."""
        p_u, p_c = np.asarray(obs.p_u, float), np.asarray(obs.p_c, float)
        if self.active <= 1:
            return g_u, U
        feasible = self._feasible(p_u, c_u)
        if self.active >= 3:                                   # L3/L4: context selects when confident enough
            g_c = int(np.argmax(p_c))
            if p_c[g_c] >= self.p.theta_c:
                return g_c, (U if g_c == g_u else A)
        g = int(feasible[np.argmax(p_c[feasible])])            # L2, and L3/L4 below theta_c: bounded selection
        return g, (U if g == g_u else B)

    def _force_now(self, obs: Observation):
        """Force the active level prescribes in this window, before any user override: (force, tag)."""
        if self.active >= 3:
            f, tag = (FIRM if obs.p_force_c >= 0.5 else LIGHT), A
        else:
            f, tag = obs.user_force, U
        if self.active >= 1 and f == FIRM and obs.fragile_conf >= self.p.theta_f:      # R5 safety floor
            f, tag = LIGHT, A
        return f, tag

    # ------------------------------------------------------------------ main step
    def step(self, obs: Observation) -> Decision:
        dec = Decision(level_configured=self.level, level_active=self.active)
        self._update_active_level(obs, dec)
        dec.level_active = self.active

        p_u = np.asarray(obs.p_u, float)
        p_c = np.asarray(obs.p_c, float)
        g_u, c_u = int(np.argmax(p_u)), float(p_u.max())
        g_c, c_c = int(np.argmax(p_c)), float(p_c.max())
        dec.g_u, dec.c_u, dec.g_c, dec.c_c = g_u, c_u, g_c, c_c
        dec.rho_hat = self.rho_hat
        dec.p_used_top, dec.g_used_top = c_u, g_u              # decoder confidence (for calibration)
        dec.activation, dec.activation_prev = float(obs.activation), float(self.prev_activation)

        if self.state == "open":
            self._step_open(obs, dec, p_u, g_u, c_u, g_c)
        elif self.state == "grasping":
            self._step_grasping(obs, dec, p_u, g_u, c_u)

        if self.grasp is not None:
            dec.ali = ali(p_u, self.grasp)
        self.prev_activation = float(obs.activation)
        return dec

    def _step_open(self, obs, dec, p_u, g_u, c_u, g_c):
        gate = obs.activation >= self.p.theta_a or self.prev_activation >= self.p.theta_a   # R1
        if not gate:
            return
        if self.preshape_shown is not None:
            # R7: the pre-shape already showed the machine's choice; closing on it now is execution, not a
            # new decision. The user can still object through R3 once the grasp is under way.
            g = self.preshape_shown
            tag = U if g == g_u else self.preshape_tag
            if self.active <= 1:                       # level dropped meanwhile: authority back to the user
                g, tag = g_u, U
        else:
            g, tag = self._select(obs, g_u, c_u)
        dec.exp_harm_gu = expected_harm(p_u, obs.harm, g_u)
        # R4 / Eq. 2 (L1 only, Table I): hold if committing to g_u costs more than waiting one window
        if self.active == 1 and dec.exp_harm_gu > obs.wait_cost:
            if self.hold_count < self.p.T_h:
                self.hold_count += 1
                dec.hold = True
                return
            g, tag = g_u, U                                  # hold limit reached: act on the user's grasp
        # R7: a machine-chosen grasp must be shown (pre-shape) at least one window before closure
        if g != g_u and self.preshape_shown != g:
            self.preshape_shown, self.preshape_tag = g, tag
            self.sel = (g_u, ali(p_u, g))
            dec.preshape = g
            return
        # closure starts
        self.state = "grasping"
        self.grasp, self.grasp_tag = g, tag
        self.g_c_at_start = g_c
        self.force, self.force_tag = self._force_now(obs)
        dec.initiate, dec.initiate_tag = True, U            # initiation is always the user's (R1)
        if self.preshape_shown is not None and g == self.preshape_shown and self.sel is not None:
            dec.sel_g_u, dec.sel_ali = self.sel             # selected one window earlier, at the pre-shape
        else:
            dec.sel_g_u, dec.sel_ali = g_u, ali(p_u, g)
        self._fill(dec)

    def _step_grasping(self, obs, dec, p_u, g_u, c_u):
        self.held_windows += 1
        # R3 (grasp): a sustained objection by an active user switches the grasp to the user's choice
        if obs.activation >= self.p.theta_a and g_u != self.grasp and c_u >= self.p.theta_o:
            self.ovr_count += 1
            if self.ovr_count >= self.p.k_o:
                self.grasp, self.grasp_tag = g_u, U
                self.ovr_count = 0
                dec.override_fired = True
        else:
            self.ovr_count = 0
        # force: what the level prescribes, unless R3 has fired for force on this object
        if self.force_overridden:
            self.force, self.force_tag = obs.user_force, U
        else:
            self.force, self.force_tag = self._force_now(obs)
            if obs.user_force != self.force:                  # R3 (force): sustained differing command
                self.force_ovr_count += 1
                if self.force_ovr_count >= self.p.k_o:
                    self.force, self.force_tag, self.force_overridden = obs.user_force, U, True
                    self.force_ovr_count = 0
                    dec.force_override_fired = True
            else:
                self.force_ovr_count = 0
        # R8: release
        if obs.user_release:
            dec.release, dec.release_tag = True, U
        elif self.active == 4 and self.held_windows >= self.p.k_release and obs.release_cue:
            dec.release, dec.release_tag = True, A
        self._fill(dec)
        if dec.release:
            self.final_grasp = self.grasp
            self.state = "done"
            self.grasp = None

    def _fill(self, dec: Decision):
        dec.grasp, dec.grasp_tag = self.grasp, self.grasp_tag
        dec.force, dec.force_tag = self.force, self.force_tag


def make_policy(level: int, params: Params | None = None) -> LevelPolicy:
    return LevelPolicy(level, params)
