"""Metrics computed from logs (paper Section IV-D).

From trial rows: team utility (primary), success, harm, completion time, severe-harm events, and utility
split by whether the context was right ("both halves").
From window rows: override rate, authority share per decision point, ALI at the selection decision,
reliance on disagreement decisions (gamma, OR, UR, DRG; Eq. 4), holds, R6 level drops, decoder calibration.

Unit of analysis = participant: `participant_summary` returns ONE row per participant x condition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .interface import A, B

KEYS = ("variant", "config", "db", "r", "session", "noise", "participant")


def reliance(init: pd.DataFrame) -> dict:
    """Course Ch 7, on DISAGREEMENT decisions only, one decision per object.

    y_H = the user's top grasp in the window the grasp was selected (sel_g_u); y_A = the context's top grasp
    (g_c); a = the grasp closed. D = 1[y_A != y_H]. follow = (a == y_A); context right = (y_A == true grasp).
    """
    d = init[init.g_c != init.sel_g_u]
    out = dict(n_disagree=len(d), gamma=np.nan, OR=np.nan, UR=np.nan, DRG=np.nan)
    if len(d) == 0:
        return out
    follow = (d.grasp == d.g_c).to_numpy()
    right = (d.g_c == d.true_grasp).to_numpy()
    out["gamma"] = float(follow.mean())
    if (~right).any():
        out["OR"] = float(follow[~right].mean())
    if right.any():
        out["UR"] = float((~follow[right]).mean())
    if right.any() and (~right).any():
        out["DRG"] = 1.0 - out["UR"] - out["OR"]
    return out


def ece(conf, correct, bins: int = 10) -> float:
    """Expected calibration error: sum_b (n_b/N) |acc(b) - conf(b)|."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return np.nan
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


def _mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def participant_summary(windows: pd.DataFrame, trials: pd.DataFrame, theta_a: float = 0.20) -> pd.DataFrame:
    """One row per (condition keys, participant)."""
    keys = [k for k in KEYS if k in trials.columns and k in windows.columns]
    wg = {(k if isinstance(k, tuple) else (k,)): g for k, g in windows.groupby(keys, sort=False)}
    rows = []
    for k, tr in trials.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        w = wg.get(k)
        if w is None:
            continue
        row = dict(zip(keys, k))
        init = w[w.initiate]
        machine = init[init.grasp_tag.isin([A, B])]
        per_trial = w.groupby("trial", sort=False)
        ovr_trial = per_trial.override_fired.any()
        act = w[w.activation >= theta_a]                       # windows in which the user is commanding
        fg = tr.first_grasp.to_numpy(dtype=float, na_value=np.nan)
        right, wrong = tr[tr.ctx_right == 1], tr[tr.ctx_right == 0]
        released = tr[tr.released == 1]
        row.update(
            n_trials=len(tr), utility=tr.utility.mean(), success=tr.success.mean(), harm=tr.harm.mean(),
            time_s=tr.time_s.mean(), severe=tr.severe.mean(), crushed=tr.crushed.mean(),
            wrong_closed=tr.wrong_closed.mean(), released=tr.released.mean(),
            first_correct=float(np.mean(fg == tr.true_grasp.to_numpy(dtype=float))),
            utility_ctx_right=_mean(right.utility), utility_ctx_wrong=_mean(wrong.utility),
            success_ctx_right=_mean(right.success), success_ctx_wrong=_mean(wrong.success),
            share_select=_mean(init.grasp_tag.isin([A, B])), share_force=_mean(init.force_tag == A),
            share_release=_mean(released.release_tag == A),
            ali_mean=_mean(init.sel_ali), ali_p95=float(init.sel_ali.quantile(0.95)) if len(init) else np.nan,
            ali_machine=_mean(machine.sel_ali),
            override_rate=float(ovr_trial.mean()) if len(ovr_trial) else np.nan,
            override_vs_machine=_mean(ovr_trial.reindex(machine.trial).to_numpy(dtype=float)),
            holds_per_object=float(per_trial.hold.sum().mean()),
            dropped=_mean(init.level_active < init.level_configured),
            decoder_conf=_mean(act.p_used_top), decoder_acc=_mean(act.g_used_top == act.true_grasp),
            ece=ece(act.p_used_top, act.g_used_top == act.true_grasp),
        )
        row.update(reliance(init))
        rows.append(row)
    return pd.DataFrame(rows)
