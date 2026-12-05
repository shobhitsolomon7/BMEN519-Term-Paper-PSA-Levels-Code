"""Rule checker: counts each rule's violation signature (paper Table II) from the window logs alone.

A non-zero count is an IMPLEMENTATION FAILURE, not a result. `check_all` returns {rule: count} and,
optionally, the offending row labels for debugging.

The checker re-derives everything from logged fields, never from the policy's internals, so it passes the
"stranger test": someone holding only the logs can decide whether a rule was broken.
"""
from __future__ import annotations

import pandas as pd

from .interface import A, B, FIRM, U, Params

ALLOWED_GRASP_TAGS = {0: {U}, 1: {U}, 2: {U, B}, 3: {U, A, B}, 4: {U, A, B}}
ALLOWED_RELEASE_TAGS = {0: {U}, 1: {U}, 2: {U}, 3: {U}, 4: {U, A}}
EPS = 1e-9


def _trials(df: pd.DataFrame):
    keys = [k for k in ("participant", "session", "trial") if k in df.columns]
    return df.groupby(keys, sort=False) if keys else [(None, df)]


def _isnum(x) -> bool:
    return x is not None and x == x                      # not None and not NaN


def check_all(df: pd.DataFrame, p: Params, return_rows: bool = False):
    """df: window rows for ONE level-policy condition (not the scripted baselines)."""
    v = {f"R{i}": [] for i in range(1, 10)}
    for _, tr in _trials(df):
        tr = tr.sort_values("window")
        prev_grasp, prev_level = None, None
        holds = ovr = held = 0
        force_override_seen = grasping = False
        preshaped = set()
        for r in tr.itertuples():
            idx = r.Index
            lvl = int(r.level_active)
            # R1: no grasp start without activation in this or the previous window
            if r.initiate and r.activation < p.theta_a and r.activation_prev < p.theta_a:
                v["R1"].append(idx)
            # R2: authority tags must match Table I for the active level
            if r.initiate and r.initiate_tag != U:
                v["R2"].append(idx)
            if r.initiate and r.grasp_tag not in ALLOWED_GRASP_TAGS[lvl]:
                v["R2"].append(idx)
            if r.initiate and lvl <= 2 and r.grasp != r.sel_g_u and r.sel_ali > p.tau + EPS:
                v["R2"].append(idx)                      # blend left the user-feasible set (Eq. 3)
            if r.release and r.release_tag not in ALLOWED_RELEASE_TAGS[lvl]:
                v["R2"].append(idx)
            force_override_seen = force_override_seen or bool(r.force_override_fired)
            if _isnum(r.grasp):
                floor = r.fragile_conf >= p.theta_f
                if lvl == 0 and r.force_tag != U:
                    v["R2"].append(idx)
                if lvl in (1, 2) and r.force_tag == A and not floor:
                    v["R2"].append(idx)                  # at L1-L2 the autonomy touches force only as the R5 floor
                if lvl >= 3 and r.force_tag == U and not force_override_seen:
                    v["R2"].append(idx)                  # at L3-L4 force is the user's only after an R3 override
            # R4: hold accounting
            if r.hold:
                holds += 1
                if holds > p.T_h or lvl != 1:
                    v["R4"].append(idx)
            if r.initiate and lvl == 1 and r.exp_harm_gu > r.wait_cost and holds < p.T_h:
                v["R4"].append(idx)
            # R7: a grasp other than the user's must have been pre-shaped in an earlier window
            if r.initiate and r.grasp != r.g_u and r.grasp not in preshaped:
                v["R7"].append(idx)
            if _isnum(r.preshape):
                preshaped.add(r.preshape)
            # R6: no autonomy-tagged selection outside the design domain; every level change is cued
            if r.initiate and r.grasp_tag == A and r.rho_hat < p.rho_min:
                v["R6"].append(idx)
            if _isnum(r.level_change) and not r.level_change_cue:
                v["R6"].append(idx)
            # R9: the system may only lower the level
            if _isnum(r.level_change) and prev_level is not None and r.level_change > prev_level \
                    and not r.level_change_by_user:
                v["R9"].append(idx)
            # R3: a sustained objection by an active user must be honoured within one window after k_o
            if grasping and _isnum(prev_grasp):
                if r.activation >= p.theta_a and r.g_u != prev_grasp and r.c_u >= p.theta_o \
                        and not r.override_fired:
                    ovr += 1
                    if ovr == p.k_o + 1:
                        v["R3"].append(idx)
                else:
                    ovr = 0
            # R5: firm force on a fragile-marked object at L1 or above, without a preceding force override
            if lvl >= 1 and _isnum(r.grasp) and r.force == FIRM and r.fragile_conf >= p.theta_f \
                    and not force_override_seen:
                v["R5"].append(idx)
            # R8: release triggers
            if grasping:
                held += 1
            if r.release:
                if r.release_tag == U and not r.user_release:
                    v["R8"].append(idx)
                if r.release_tag == A and not (lvl == 4 and r.release_cue and held >= p.k_release):
                    v["R8"].append(idx)
            if r.initiate:
                grasping = True
            if r.release:
                grasping = False
            prev_grasp, prev_level = r.grasp, r.level_active
    counts = {k: len(set(x)) for k, x in v.items()}
    return (counts, v) if return_rows else counts
