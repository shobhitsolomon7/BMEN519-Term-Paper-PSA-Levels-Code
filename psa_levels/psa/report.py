"""Writes results_text.md (readable) and paper_numbers.json (the tokens fill_paper.py puts into the paper),
so that no number in Section V is ever typed by hand."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import stats as S
from .analysis import SHORT, _sel, _vec, crossover_point, pair
from .runner import ABLATION, LEVEL_NAMES as L, config_names

MINUS = "−"
KEY = {"User-only (L0)": "L0", "L1 Guarded": "L1", "L2 Bounded selection": "L2", "L3 Supervised": "L3",
       "L4 Conditional": "L4", "Simple blend": "Bl", "Autonomy-only": "Au", "Oracle": "Or"}
NA = "n/a"
NONE = "none in the tested range"


def _ok(x):
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and np.isfinite(x)


def num(x, k=3, sign=False):
    if not _ok(x):
        return NA
    s = f"{abs(float(x)):.{k}f}"
    if float(s) == 0:
        return s
    return (MINUS if x < 0 else ("+" if sign else "")) + s


def ci(lo, hi, k=3):
    return f"[{num(lo, k)}, {num(hi, k)}]" if _ok(lo) and _ok(hi) else NA


def pct(x, k=0):
    return f"{100 * float(x):.{k}f}" if _ok(x) else NA


def pval(p):
    """'= 0.012' or '< 0.001'. The relation is part of the value, so the paper's 'p «p_H1»' reads correctly."""
    if not _ok(p):
        return "= " + NA
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _mean(summ, cfg, col, **sel):
    d = _sel(summ[summ.config == cfg], **sel)
    return float(d[col].mean()) if len(d) else np.nan


def _diff(T, name, t, k=3):
    """Tokens for one paired comparison: d_<name>, ci_<name>, dz_<name>."""
    T[f"d_{name}"] = num(t["mean_diff"], k, sign=True)
    T[f"ci_{name}"] = ci(t["ci_lo"], t["ci_hi"], k)
    T[f"dz_{name}"] = num(t["dz"], 2)


class _Once(dict):
    """A dict that refuses to overwrite a key: two different numbers must never share a token name."""

    def __setitem__(self, k, v):
        if k in self:
            raise KeyError(f"token name used twice: {k}")
        super().__setitem__(k, v)


def tokens(out, main_s, sweep_s, drift_s, noise_s, H, rules, xr, xn, sens, params, r_main, perwin_s=None,
           raw_s=None, base_chk=None, acc_link=None):
    T: dict[str, str] = _Once()
    db2, db3 = dict(db="DB2", r=r_main), dict(db="DB3", r=r_main)
    d2 = _sel(main_s, **db2)
    # ---- quality checks and sample
    qc_path = os.path.join(out, "qc.csv")
    qc = pd.read_csv(qc_path) if os.path.exists(qc_path) else pd.DataFrame(
        columns=["db", "participant", "day", "kind", "issue"])
    for db in ("DB2", "DB3"):
        T[f"qc_ch_{db.lower()}"] = str(int(((qc.db == db) & (qc.kind == "channel")).sum()))
    # DB6 stores 16 EMG columns for 14 electrodes: up to two empty columns per recording are the dataset's
    # design, not a quality problem, and are not counted here (they are still listed in qc.csv)
    ch6 = qc[(qc.db == "DB6") & (qc.kind == "channel")]
    empty = ch6.issue.astype(str).str.contains("empty")
    by_design = int(empty.groupby([ch6.participant, ch6.day]).sum().clip(upper=2).sum()) if len(ch6) else 0
    T["qc_ch_db6"] = str(len(ch6) - by_design)
    T["qc_relabel"] = str(int(((qc.kind == "label") & qc.issue.astype(str).str.contains("used stimulus")).sum()))
    T["qc_seg"] = str(int((qc.kind == "segment").sum()))
    T["qc_missing"] = str(int(((qc.kind == "label") & qc.issue.astype(str).str.contains("not recorded")).sum()))
    u0 = d2[d2.config == L[0]]
    T["n_heldout"] = str(int(u0.participant.nunique()))
    T["n_db3"] = str(int(_sel(main_s, **db3).participant.nunique()))
    T["n_obj"] = num(u0.n_trials.mean(), 0)
    T["acc"], T["acc_min"], T["acc_max"] = pct(u0.first_correct.mean()), pct(u0.first_correct.min()), \
        pct(u0.first_correct.max())
    T["acc_db3"] = pct(_mean(main_s, L[0], "first_correct", **db3))
    T["conf"], T["wacc"], T["ece"] = num(u0.decoder_conf.mean(), 2), num(u0.decoder_acc.mean(), 2), \
        num(u0.ece.mean(), 2)
    T["viol"] = str(int(rules.total.sum()))
    T["n_win"] = f"{int(rules.windows.sum()):,}"
    T["theta_a"] = num(params.theta_a, 2)
    # ---- Table V
    for i, c in enumerate(config_names()):       # Table V cells: tu0..tu7, ts0.., th0.., tt0.., to0.., ta0.., td0.. (row i)
        k = KEY[c]
        d = d2[d2.config == c]
        lo, hi = S.bootstrap_ci(d.utility.values) if len(d) else (np.nan, np.nan)
        T[f"tu{i}"] = f"{num(d.utility.mean(), 2)} {ci(lo, hi, 2)}" if len(d) else NA
        T[f"ts{i}"] = num(d.success.mean(), 2) if len(d) else NA
        T[f"th{i}"] = num(d.harm.mean(), 2) if len(d) else NA
        T[f"to{i}"] = pct(d.override_rate.mean()) if len(d) else NA      # objects on which R3 fired (%)
        T[f"tt{i}"] = num(d.time_s.mean(), 2) if len(d) else NA
        T[f"ta{i}"] = num(d.ali_mean.mean(), 3) if len(d) else NA
        T[f"td{i}"] = num(d.DRG.mean(), 2) if len(d) else NA
        T[f"u_{k}"] = num(d.utility.mean(), 3) if len(d) else NA
        T[f"sev_{k}"] = pct(d.severe.mean(), 1) if len(d) else NA
    # ---- main comparisons on held-out DB2
    for a, b in (("L2", "L0"), ("L2", "Au"), ("L2", "Bl"), ("L1", "L0"), ("L3", "L0"), ("L4", "L3"), ("L3", "L2")):
        ca = next(c for c in KEY if KEY[c] == a)
        cb = next(c for c in KEY if KEY[c] == b)
        _diff(T, f"{a}_{b}", pair(main_s, ca, cb, **db2))
    for half in ("right", "wrong"):
        for a in ("L2", "L3"):
            ca = next(c for c in KEY if KEY[c] == a)
            T[f"d_{a}_L0_{half}"] = num(pair(main_s, ca, L[0], f"utility_ctx_{half}", **db2)["mean_diff"], 3, True)
    _diff(T, "harm_L1", pair(main_s, L[1], L[0], "harm", **db2))
    _diff(T, "time_L1", pair(main_s, L[1], L[0], "time_s", **db2), k=2)
    T["holds_L1"] = num(_mean(main_s, L[1], "holds_per_object", **db2), 1)
    for k, c in (("L2", L[2]), ("L3", L[3]), ("Bl", "Simple blend")):
        T[f"sel_{k}"] = pct(_mean(main_s, c, "share_select", **db2))
        T[f"ali_{k}m"] = num(_mean(main_s, c, "ali_machine", **db2), 3)
        x = S.one_sample_test(_sel(main_s[main_s.config == c], **db2).DRG.values)
        T[f"drg_{k}"] = num(x["mean_diff"], 2)
        T[f"ci_drg_{k}"] = ci(x["ci_lo"], x["ci_hi"], 2)
    T["ovr_L3"] = pct(_mean(main_s, L[3], "override_vs_machine", **db2))
    T["rel_L4"] = pct(_mean(main_s, L[4], "share_release", **db2))
    # ---- DB3
    T["u_L0_db3"] = num(_mean(main_s, L[0], "utility", **db3), 3)
    _diff(T, "L2_L0_db3", pair(main_s, L[2], L[0], **db3))
    T["rho_H4"] = num(H["H4"]["rho"], 2) if "H4" in H else NA
    # ---- hypotheses
    for k in ("H1", "H2", "H3", "H4", "H5", "H6"):
        if k in H:
            T[k] = "supported" if H[k]["holm"]["reject"] else "not supported"
            T[f"p_{k}"] = pval(H[k]["p"])
        else:
            T[k], T[f"p_{k}"] = "not tested", NA
    T["H1_did"] = "did" if T["H1"] == "supported" else "did not"
    # ---- values that are whole phrases, so the paper reads correctly when DB3 or DB6 has not been run yet
    has_db3, has_db6 = int(T["n_db3"]) > 0, "H5" in H
    parts = [f"{T['qc_ch_db2']} channels in DB2"]
    if has_db3:
        parts.append(f"{T['qc_ch_db3']} in DB3")
    if has_db6:
        parts.append(f"{T['qc_ch_db6']} in DB6 (not counting the two EMG columns that DB6 leaves empty by design)")
    T["qc_channels"] = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    T["acc_range"] = (f"(range {T['acc_min']}–{T['acc_max']}% across participants"
                      + (f"; DB3 {T['acc_db3']}%)" if has_db3 else ")"))
    if has_db3 and "H4" in H:
        T["S_H4"] = (f"On the {T['n_db3']} DB3 participants, user-only reached {T['u_L0_db3']} and L2 minus "
                     f"user-only was {T['d_L2_L0_db3']} (95% CI {T['ci_L2_L0_db3']}); configuration means on DB3 "
                     f"and DB2 had a Spearman correlation of {T['rho_H4']}, and H4 was {T['H4']} (p {T['p_H4']}).")
    else:
        T["S_H4"] = ("The DB3 recordings had not been processed when this draft was written, so H4 has not been "
                     "tested yet.")
    try:
        with open(os.path.join(out, "split.json"), encoding="utf-8") as f:
            T["n_dev"] = str(len(json.load(f)["development"]))
    except (OSError, KeyError, ValueError):
        T["n_dev"] = NA
    T["H2_did"] = "did" if T["H2"] == "supported" else "did not"
    T["H3_did"] = "did" if T["H3"] == "supported" else "did not"
    T["H6_did"] = "did" if T["H6"] == "supported" else "did not"
    # ---- stress test 1: context reliability
    for k, c in (("L1", L[1]), ("L2", L[2]), ("L3", L[3]), ("L4", L[4]), ("Bl", "Simple blend")):
        x = crossover_point(xr, "r", c, "low")
        T[f"x_r_{k}"] = NA if xr is None or not len(xr) else (NONE if x is None else f"r = {x:g}")
        x = crossover_point(xn, "noise", c, "high")
        T[f"x_n_{k}"] = NA if xn is None or not len(xn) else (NONE if x is None else f"SD = {x:g}")
    if sweep_s is not None and len(sweep_s):
        from .analysis import _band
        hi, lo = _band(sweep_s, lo=0.9), _band(sweep_s, hi=0.6)
        _diff(T, "L3_L2_hi", pair(hi, L[3], L[2]))
        _diff(T, "L3_L2_lo", pair(lo, L[3], L[2]))
        _diff(T, "L3x_L2_hi", pair(hi, ABLATION, L[2]))             # L3 with R6 disabled
        _diff(T, "L3x_L2_lo", pair(lo, ABLATION, L[2]))
        _diff(T, "R6_lo", pair(lo, L[3], ABLATION))                 # what the R6 fallback buys at low r
        x = crossover_point(xr, "r", ABLATION, "low")
        T["x_r_L3x"] = NONE if x is None else f"r = {x:g}"
        rmin = float(sweep_s.r.min())
        T["r_min"] = f"{rmin:g}"
        T["drop_L3_rmin"] = pct(_mean(sweep_s, L[3], "dropped", r=rmin))
        x3 = crossover_point(xr, "r", L[3], "low")
        T["abs_cross"] = (f"supervised selection (L3) fell below user-only control once context reliability "
                          f"dropped to {x3:g}" if x3 is not None else
                          "supervised selection (L3) did not fall below user-only control at any tested "
                          "context reliability (0.5 to 0.95)")
    else:
        for n in ("L3_L2_hi", "L3_L2_lo", "L3x_L2_hi", "L3x_L2_lo", "R6_lo"):
            T[f"d_{n}"] = T[f"ci_{n}"] = T[f"dz_{n}"] = NA
        T["r_min"] = T["drop_L3_rmin"] = T["x_r_L3x"] = NA
        T["abs_cross"] = "the reliability sweep was not run"
    # ---- stress test 2: decoder noise
    if noise_s is not None and len(noise_s):
        nz = sorted(noise_s.noise.unique())
        T["u_L0_n0"] = num(_mean(noise_s, L[0], "utility", noise=float(nz[0])), 3)
        T["u_L0_nmax"] = num(_mean(noise_s, L[0], "utility", noise=float(nz[-1])), 3)
        T["acc_nmax"] = pct(_mean(noise_s, L[0], "first_correct", noise=float(nz[-1])))
        T["n_max"] = f"{nz[-1]:g}"
    else:
        T["u_L0_n0"] = T["u_L0_nmax"] = T["acc_nmax"] = T["n_max"] = NA
    # ---- stress test 3: day-to-day shift (DB6)
    if "H5" in H:
        drop = H["H5"]["drop"]
        for k, c in (("L0", L[0]), ("L2", L[2]), ("L3", L[3])):
            v = drop[drop.config == c].utility.values
            lo_, hi_ = S.bootstrap_ci(v)
            T[f"drop_{k}"] = num(v.mean() if len(v) else np.nan, 3)
            T[f"ci_drop_{k}"] = ci(lo_, hi_)
        T["n_db6"] = str(int(drop.participant.nunique()))
        T["S_H5"] = (f"From day 1 to later days of DB6 ({T['n_db6']} participants), utility dropped by "
                     f"{T['drop_L0']} at L0 (95% CI {T['ci_drop_L0']}), {T['drop_L2']} at L2 and {T['drop_L3']} at "
                     f"L3; H5 was {T['H5']} (p {T['p_H5']}).")
    else:
        T["S_H5"] = ("The five-day DB6 recordings had not been processed when this draft was written, so H5 has "
                     "not been tested yet.")
        for k in ("L0", "L2", "L3"):
            T[f"drop_{k}"] = T[f"ci_drop_{k}"] = NA
        T["n_db6"] = NA
    # ---- sensitivity
    if sens is not None and len(sens) > 1:
        v = sens[sens.variant != "frozen"]
        T["n_sens"] = str(len(v))
        T["sens_sign"] = f"{int(v.same_sign.sum())} of {len(v)}"
        T["sens_best"] = f"{int(v.same_best.sum())} of {len(v)}"
    else:
        T["n_sens"] = T["sens_sign"] = T["sens_best"] = NA
    # ---- scenario leg
    sc_path = os.path.join(out, "scenarios.csv")
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path)
        n, nc = sc[~sc.id.str.startswith("NC")], sc[sc.id.str.startswith("NC")]
        T["scen_pass"], T["scen_total"] = str(int(n.passed.sum())), str(len(n))
        T["nc_failed"], T["nc_total"] = str(int((~nc.passed).sum())), str(len(nc))
    # ---- goal belief across windows (Chapter 10) and its single-window ablation
    T["b_beta"], T["b_eps"], T["b_floor"] = f"{params.beta:g}", f"{params.eps:g}", f"{params.b_floor:g}"
    lv = {KEY[L[i]]: d2[d2.config == L[i]].utility.mean() for i in range(5)}
    T["best_level"] = max(lv, key=lv.get) if len(d2) else NA
    T["ali_L3_L2"] = num(d2[d2.config == L[3]].ali_mean.mean() - d2[d2.config == L[2]].ali_mean.mean(), 3, True)
    if perwin_s is not None and len(perwin_s):
        pw = _sel(perwin_s, **db2)
        p0 = pw[pw.config == L[0]]
        T["pw_acc"] = pct(p0.first_correct.mean())
        T["pw_conf"], T["pw_wacc"], T["pw_ece"] = num(p0.decoder_conf.mean(), 2), num(p0.decoder_acc.mean(), 2), \
            num(p0.ece.mean(), 2)
        T["pw_sel_L2"] = pct(_mean(perwin_s, L[2], "share_select", **db2))
        for k, c in (("L0", L[0]), ("L1", L[1]), ("L2", L[2]), ("L3", L[3]), ("Bl", "Simple blend")):
            T[f"pw_u_{k}"] = num(pw[pw.config == c].utility.mean(), 3)
            x, y = _vec(main_s, c, "utility", **db2), _vec(perwin_s, c, "utility", **db2)
            idx = x.index.intersection(y.index)
            t = S.paired_test(x[idx].values, y[idx].values)
            T[f"dB_{k}"], T[f"ci_dB_{k}"] = num(t["mean_diff"], 3, True), ci(t["ci_lo"], t["ci_hi"])
        _diff(T, "pw_L1_L0", pair(perwin_s, L[1], L[0], **db2))
        _diff(T, "pw_L2_L0", pair(perwin_s, L[2], L[0], **db2))
    # ---- review items: uncalibrated ablation, checker on baselines, accuracy link, informative confidence, sample
    if raw_s is not None and len(raw_s):
        rw = _sel(raw_s, **db2)
        r0 = rw[rw.config == L[0]]
        T["raw_conf"], T["raw_wacc"], T["raw_ece"] = num(r0.decoder_conf.mean(), 2), num(r0.decoder_acc.mean(), 2), \
            num(r0.ece.mean(), 2)
        T["raw_acc"] = pct(r0.first_correct.mean())
        _diff(T, "raw_L1_L0", pair(raw_s, L[1], L[0], **db2))
        _diff(T, "raw_L2_L0", pair(raw_s, L[2], L[0], **db2))
        T["raw_sel_L2"] = pct(_mean(raw_s, L[2], "share_select", **db2))
    tpath = os.path.join(out, "main_trials.csv.gz")
    if os.path.exists(tpath):
        tt = pd.read_csv(tpath, usecols=lambda c: c in ("db", "config", "participant", "temp", "premature", "r"))
        t2 = tt[(tt.db == "DB2") & (tt.config == L[0])]
        if "temp" in tt and len(t2):
            T["temp_med"] = num(t2.groupby("participant").temp.median().median(), 2)
            T["temp_min"], T["temp_max"] = num(t2.temp.min(), 2), num(t2.temp.max(), 2)
        if "premature" in tt:
            au = tt[(tt.db == "DB2") & (tt.config == "Autonomy-only")]
            if len(au):
                T["prem_Au"] = pct(au.premature.mean())
        ids = sorted(tt[tt.db == "DB2"].participant.unique())
        T["ids_heldout"] = ", ".join(str(i).replace("DB2_S", "").lstrip("0") or "0" for i in ids)
    if base_chk is not None and len(base_chk):
        for cfg, k in (("Simple blend", "Bl"), ("Autonomy-only", "Au")):
            b = base_chk[base_chk.config == cfg]
            if len(b):
                b = b.iloc[0]
                T[f"chk_{k}_total"], T[f"chk_{k}_win"] = f"{int(b.total):,}", f"{int(b.windows):,}"
                T[f"chk_{k}_R1"], T[f"chk_{k}_R2"] = f"{int(b.R1):,}", f"{int(b.R2):,}"
    if acc_link:
        T["acc_rho"], T["acc_p"] = num(acc_link["rho"], 2, True), pval(acc_link["p"])
        T["acc_npos"], T["acc_n"] = str(acc_link["n_pos"]), str(acc_link["n"])
        T["acc_sig"] = "yes" if acc_link["p"] < 0.05 else "no"
        T["acc_best"], T["acc_best_diff"] = pct(acc_link["best_acc"]), num(acc_link["best_diff"], 3, True)
    spath = os.path.join(out, "sens_trials.csv.gz")
    if os.path.exists(spath):
        st = pd.read_csv(spath)
        m = st.groupby(["variant", "config", "participant"]).utility.mean().unstack(1)
        name = "informative context confidence"
        if name in m.index.get_level_values(0):
            for k, c in (("L3", L[3]), ("L2", L[2])):
                d_inf = (m.loc[name][c] - m.loc[name][L[0]]).dropna()
                d_frz = (m.loc["frozen"][c] - m.loc["frozen"][L[0]]).dropna()
                t = S.paired_test(d_inf.values, np.zeros(len(d_inf)))
                T[f"inf_{k}_L0"], T[f"ci_inf_{k}_L0"] = num(t["mean_diff"], 3, True), ci(t["ci_lo"], t["ci_hi"])
                T[f"frz_{k}_L0"] = num(d_frz.mean(), 3, True)
    narrative(T)
    return T


def _f(T, k):
    """A token back as a number (None if it is not one)."""
    try:
        return float(str(T[k]).replace("\u2212", "-").replace("+", "").replace("%", "").replace(",", ""))
    except (KeyError, ValueError):
        return None


def _c(T, k):
    """A confidence-interval token '[lo, hi]' back as two numbers."""
    try:
        lo, hi = str(T[k]).strip("[]").replace("\u2212", "-").split(",")
        return float(lo), float(hi)
    except (KeyError, ValueError):
        return None, None


def _mag(T, k):
    """A signed token without its sign: '-0.206' -> '0.206'."""
    return str(T.get(k, NA)).lstrip("+\u2212-")


def narrative(T):
    """Sentences of the abstract, Section V-D, the Discussion and the Conclusion whose wording depends on how the
    results came out. Each has one branch per outcome, so the paper reads correctly whatever the run produced.
    T['narrative_review'] lists the outcomes the authors must read the Discussion against."""
    g = lambda k: T.get(k, NA)                                                      # noqa: E731
    review = []
    h1, h3, h5 = g("H1") == "supported", g("H3") == "supported", g("H5")
    best = g("best_level")
    # ---- abstract
    cross = g("abs_cross")
    lo_b, hi_b = _c(T, "ci_L2_Bl")
    if hi_b is not None and hi_b < 0:
        trade = (f"the agency budget cost utility (L2 minus blend {g('d_L2_Bl')}, 95% CI {g('ci_L2_Bl')}) and bought "
                 f"agency (mean Agency Loss Index {g('ta2')} against {g('ta5')}), so L2 is the agency-preserving "
                 f"point of a performance\u2013agency trade-off")
    elif lo_b is not None and lo_b > 0:
        trade = (f"the agency budget cost no utility (L2 minus blend {g('d_L2_Bl')}, 95% CI {g('ci_L2_Bl')}) at a "
                 f"lower mean Agency Loss Index ({g('ta2')} against {g('ta5')})")
    else:
        trade = (f"L2 and the blend did not differ reliably in utility ({g('d_L2_Bl')}, 95% CI {g('ci_L2_Bl')}), at "
                 f"a mean Agency Loss Index of {g('ta2')} against {g('ta5')}")
    u = lambda i: str(g(f"tu{i}")).split(" ")[0]                                   # noqa: E731
    T["S_abs"] = (f"On {g('n_heldout')} held-out participants, harm-weighted utility per object was {u(0)} for the "
                  f"user alone, {u(1)} for the guarded level (L1), {u(2)} for bounded selection (L2), {u(5)} for an "
                  f"unbudgeted blend and {u(6)} for the autonomy alone. L2 {g('H1_did')} beat both the user alone and "
                  f"the autonomy alone, and {trade}.")
    # ---- stress tests
    names = dict(L1="L1", L2="L2", L3="L3", L4="L4", Bl="the simple blend")
    xr = {k: g(f"x_r_{k}") for k in names}
    hit = {k: v for k, v in xr.items() if v not in (NONE, NA)}
    x3x = g("x_r_L3x")
    x3x_val = None if x3x in (NONE, NA) else x3x.replace("r = ", "")
    if g("r_min") == NA:
        T["S_xr"] = "The reliability sweep was not run."
    else:
        first = (f"From a context reliability of 0.95 down to {g('r_min')}, no level and not the simple blend "
                 f"crossed below user-only" if not hit else
                 "Moving down from a context reliability of 0.95, the crossover below user-only was at "
                 + ", ".join(f"{v.replace('r = ', '')} for {names[k]}" for k, v in hit.items())
                 + ("; the other configurations did not cross" if len(hit) < len(names) else ""))
        T["S_xr"] = first + (f"; L3 with R6 disabled did, at {x3x_val}." if x3x_val else
                             "; L3 with R6 disabled did not cross either.")
    xn = {k: g(f"x_n_{k}") for k in names}
    hitn = {k: v for k, v in xn.items() if v not in (NONE, NA)}
    T["S_xn"] = ("and no level crossed below user-only" if not hitn else
                 "and the crossover below user-only was at a noise SD of "
                 + ", ".join(f"{v.replace('SD = ', '')} for {names[k]}" for k, v in hitn.items()))
    r6_lo, _ = _c(T, "ci_R6_lo")
    r6_ok = r6_lo is not None and r6_lo > 0
    if x3x_val:
        T["S_stress_link"] = (f"The tests locate where the approach stops helping: without R6, L3 is worse than no "
                              f"assistance at a context reliability of {x3x_val}"
                              + ("." if "L3" not in hit else f", and with R6 it still crosses at "
                                                             f"{hit['L3'].replace('r = ', '')}."))
    elif hit or hitn:
        T["S_stress_link"] = "The tests locate where the approach stops helping, configuration by configuration."
    else:
        T["S_stress_link"] = ("In the tested ranges no configuration of the scheme fell below user-only control, "
                              "so these tests did not find where the approach stops helping.")
    # ---- calibration and belief ablation (uncalibrated single windows -> temperature-scaled -> belief)
    if "pw_acc" in T and "raw_ece" in T:
        T["S_belief"] = (
            f"Temperature scaling (median T = {g('temp_med')}) changed the single-window calibration error from "
            f"{g('raw_ece')} to {g('pw_ece')}; the belief across windows gave {g('ece')} (confidence {g('conf')} "
            f"against accuracy {g('wacc')}). L1 minus user-only was {g('d_raw_L1_L0')} uncalibrated, "
            f"{g('d_pw_L1_L0')} calibrated and {g('d_L1_L0')} with the belief; L2 closed a grasp other than the "
            f"user\u2019s on {g('raw_sel_L2')}%, {g('pw_sel_L2')}% and {g('sel_L2')}% of objects.")
    else:
        T["S_belief"] = "The calibration and belief ablations had not been run when this draft was written."
        review.append("The ablations (steps perwin and raw) were not run: Section V-D says so.")
    # ---- can the checker fail? (run on the baselines outside the scheme)
    if "chk_Bl_total" in T:
        tb, ta = g("chk_Bl_total"), g("chk_Au_total")
        T["S_checker"] = (
            f"Run on the two baselines outside the scheme, the same checker did report violations: {tb} in "
            f"{g('chk_Bl_win')} windows for the simple blend judged as L2 ({g('chk_Bl_R2')} of R2) and {ta} in "
            f"{g('chk_Au_win')} for autonomy-only judged as L4 ({g('chk_Au_R1')} of R1)."
            if tb != "0" or ta != "0" else
            "Run on the two baselines outside the scheme, the checker reported no violation either, so its ability "
            "to fail rests on the negative controls alone.")
    else:
        T["S_checker"] = "The checker had not been run on the baselines when this draft was written."
    # ---- why the blend does well, and whether it depends on the decoder
    if "acc_rho" in T:
        T["S_blend"] = (
            f"Across the {g('acc_n')} held-out participants, L2 minus blend correlated with first-grasp accuracy at "
            f"Spearman \u03c1 = {g('acc_rho')} (p {g('acc_p')}); L2 was ahead of the blend for {g('acc_npos')} of "
            f"{g('acc_n')}. Autonomy-only started before the user\u2019s activation on "
            f"{g('prem_Au')}% of objects and was charged a false closure each time.")
    else:
        T["S_blend"] = "With fewer than four held-out participants this comparison could not be computed."
        review.append("Too few held-out participants for the L2-minus-blend comparison: Section V-C says so.")
    T["S_inf"] = (f"With context confidence made informative, L3 minus user-only was {g('inf_L3_L0')} (95% CI "
                  f"{g('ci_inf_L3_L0')}), against {g('frz_L3_L0')} with uninformative confidence."
                  if "inf_L3_L0" in T else "The run with informative context confidence had not been made.")
    # ---- Discussion: answer to the gap
    audit_ok = g("viol") == "0" and g("scen_pass") == g("scen_total")
    s = (f"The gap was a scheme for stating and auditing how much the hand decides, and that part "
         f"{'held' if audit_ok else 'did not hold cleanly'}: the checker found {g('viol')} violations of R1\u2013R9 "
         f"in {g('n_win')} windows, {g('scen_pass')} of {g('scen_total')} scenario predictions matched the logs, and "
         f"{g('nc_failed')} of {g('nc_total')} non-conforming policies were caught. ")
    tail = ", which shares no selection at all" if best in ("L0", "L1") else ""
    s += (f"On outcomes, L2 beat both the user alone and the autonomy alone (H1), and the best level in the main "
          f"comparison was {best}{tail}." if h1 else
          f"The scheme does not show that sharing more authority gives better outcomes: H1 was not supported, and "
          f"the best level in the main comparison was {best}{tail}.")
    T["S_disc_gap"] = s
    review.append(f"H1 was {g('H1')}; the best level was {best}.")
    # ---- Discussion: relation to prior work
    s = ("L1 is rejection [43] with the threshold set by cost: " +
         (f"it lowered harm by {_mag(T, 'd_harm_L1')} for {_mag(T, 'd_time_L1')} s per object, the same trade of "
          f"errors for delay. " if h3 else
          f"here it changed harm by {g('d_harm_L1')} and completion time by {g('d_time_L1')} s per object, so the "
          f"expected trade of errors for delay was not confirmed (H3). "))
    s += ("The feasible-set benchmark found the budgeted policy ahead of confidence-weighted blending in accuracy "
          "at a far lower agency loss [52]. ")
    a2, a5 = _f(T, "ta2"), _f(T, "ta5")
    lo, hi = _c(T, "ci_L2_Bl")
    agency = a2 is not None and a5 is not None and a2 < a5
    s += (f"We {'reproduce' if agency else 'do not reproduce'} the agency result (mean ALI {g('ta2')} against "
          f"{g('ta5')})")
    if hi is not None and hi < 0:
        s += f"{' but not' if agency else ' or'} the performance result: the blend exceeded L2 by {_mag(T, 'd_L2_Bl')}. "
    elif lo is not None and lo > 0:
        s += f"{' and' if agency else ' but do reproduce'} the performance result: L2 exceeded the blend by {_mag(T, 'd_L2_Bl')}. "
    else:
        s += f"; in utility the two did not differ reliably ({g('d_L2_Bl')}, 95% CI {g('ci_L2_Bl')}). "
    means = {n: float(str(g(f"tu{i}")).split(" ")[0].replace("\u2212", "-")) for i, n in enumerate(
        ["L0", "L1", "L2", "L3", "L4", "the blend", "autonomy-only"]) if g(f"tu{i}") != NA}
    if means and max(means, key=means.get) == "the blend":
        rho = _f(T, "acc_rho")
        if rho is None:
            dep = ""
        elif rho > 0 and g("acc_sig") == "yes":
            dep = " The gap narrowed as decoders improved (Section V-C)."
        else:
            dep = " In this sample the gap did not depend detectably on decoder accuracy (Section V-C)."
        s += (f"The blend had the best utility short of the oracle: with a first closure right on {g('acc')}% of "
              f"objects, overruling the decoder more often pays.{dep} ")
    cf, ac = _f(T, "conf"), _f(T, "wacc")
    over = cf is not None and ac is not None and cf - ac >= 0.05
    s += (f"The belief\u2019s confidence ({g('conf')}) ran ahead of its accuracy ({g('wacc')}), which narrows the "
          f"feasible set: L2 departed from the user\u2019s grasp on {g('sel_L2')}% of objects. " if over else
          f"The belief was close to calibrated (confidence {g('conf')}, accuracy {g('wacc')}), and L2 departed from "
          f"the user\u2019s grasp on {g('sel_L2')}% of objects. ")
    if x3x_val:
        s += (f"Systematic autonomy errors pushed shared control below manual control in [51]; without a fallback "
              f"we see the same (L3 below user-only at a context reliability of {x3x_val}), and R6 "
              f"{'removed it' if 'L3' not in hit else 'did not remove it'}. ")
    else:
        s += ("Systematic autonomy errors pushed shared control below manual control in [51]; in our sweep L3 "
              "stayed at or above user-only even without its fallback. ")
    T["S_disc_prior"] = s.strip()
    review.append(f"H3 was {g('H3')}; L2 minus blend {g('d_L2_Bl')} {g('ci_L2_Bl')}; confidence {g('conf')} vs "
                  f"accuracy {g('wacc')}.")
    # ---- Discussion: implications
    lo1, _ = _c(T, "ci_L1_L0")
    s = (f"First, the cheapest step needs no scene sensor: holding when the expected harm exceeds the cost of "
         f"waiting took severe-harm events from {g('sev_L0')}% to {g('sev_L1')}% of objects. "
         if best == "L1" and lo1 is not None and lo1 > 0 else
         f"First, the best level here was {best}; the hold of L1, which needs no scene sensor, took severe-harm "
         f"events from {g('sev_L0')}% to {g('sev_L1')}% of objects. ")
    s += ("Second, an agency budget should be set on calibrated probabilities. " if over else "")
    s += (f"{'Third' if over else 'Second'}, L3 should not be offered without R6, which was worth {g('d_R6_lo')} when the context was "
          f"unreliable. " if r6_ok else
          f"{'Third' if over else 'Second'}, R6 changed the utility of L3 by {g('d_R6_lo')} (95% CI {g('ci_R6_lo')}) when the context was "
          f"unreliable, which does not by itself establish its value. ")
    s += (f"For the wearer, each level has a stated price, the performance-for-agency trade of [17] in controller "
          f"terms: at a context reliability of 0.8, moving from L2 to L3 changed utility by {g('d_L3_L2')} per "
          f"object and mean ALI by {g('ali_L3_L2')}, an exchange only the user may accept (R9).")
    T["S_disc_impl"] = s
    review.append(f"R6 at low reliability: {g('d_R6_lo')} {g('ci_R6_lo')}; L3 minus L2: {g('d_L3_L2')}.")
    # ---- Discussion: where it breaks
    s = ("1) Eq. 2 assumes a calibrated probability; " +
         ("the belief is overconfident (Section V-B), so L1 waits too rarely. " if over else
          f"the belief\u2019s confidence ({g('conf')}) matches its accuracy ({g('wacc')}) only on average. "))
    s += ("2) R3 hears the user only through the decoder, and a belief settled on the wrong grasp takes several "
          "windows to turn. "
          "3) Context confidence was drawn independently of correctness, so only the confidence threshold and "
          "the reliability estimate could protect L3 when the context was wrong (Section V-C). 4) The policies are myopic: they "
          f"never act to learn the user\u2019s goal, as a planner over the belief could. ")
    if h5 == "supported":
        s += f"5) H5 was supported, but on only {g('n_db6')} participants."
    elif h5 == "not supported":
        d0 = _f(T, "drop_L0")
        s += ("5) H5 was not supported: there was little day-to-day drop for L2 and L3 to absorb (Section V-D)."
              if d0 is not None and abs(d0) < 0.05 else "5) H5 was not supported (Section V-D).")
    else:
        s += "5) H5 has not been tested."
    T["S_disc_limits"] = s
    # ---- Conclusion
    T["S_concl"] = (
        f"The scheme could be implemented and audited: {g('scen_pass')} of {g('scen_total')} scenario checks passed "
        f"and the checker found {g('viol')} rule violations in {g('n_win')} replayed windows. On held-out "
        f"participants the guarded level differed from user-only "
        f"control by {g('d_L1_L0')} (95% CI {g('ci_L1_L0')}) and bounded selection by {g('d_L2_L0')}; "
        f"bounded selection {g('H1_did')} beat both the user alone and the autonomy alone.")
    T["narrative_review"] = " | ".join(review)


def write_results(out, main_s, sweep_s, drift_s, noise_s, H, rules, xr, xn, sens, params, r_main, mock,
                  perwin_s=None, raw_s=None, base_chk=None, acc_link=None):
    T = tokens(out, main_s, sweep_s, drift_s, noise_s, H, rules, xr, xn, sens, params, r_main, perwin_s,
               raw_s, base_chk, acc_link)
    g = lambda k: T.get(k, NA)                                                      # noqa: E731
    lines = ["> MOCK DATA: THESE NUMBERS ARE FAKE AND MUST NOT BE REPORTED\n" if mock else "",
             "# Numbers for Section V (generated by run_all.py; do not edit by hand)\n",
             f"**Quality checks.** Channels excluded: DB2 {g('qc_ch_db2')}, DB3 {g('qc_ch_db3')}, DB6 "
             f"{g('qc_ch_db6')} (not counting the two EMG columns that DB6 leaves empty by design). Segments "
             f"shorter than 1 s excluded: {g('qc_seg')}. Intended grasps not recorded for a participant: "
             f"{g('qc_missing')}. Details: qc.csv."
             + ("" if g('qc_relabel') == "0" else
                f"\n\n**CHECK THE PAPER.** {g('qc_relabel')} file(s) had no restimulus/rerepetition, so the "
                f"original labels were used for them. Section IV-A says the relabelled variables were used: "
                f"name the exceptions there (they are listed in qc.csv).") + "\n",
             f"**Sample.** Held-out DB2: {g('n_heldout')} participants, {g('n_obj')} objects each per "
             f"configuration; DB3: {g('n_db3')} participants. User-only first grasp correct on {g('acc')}% of "
             f"objects (range {g('acc_min')}-{g('acc_max')}%; DB3 {g('acc_db3')}%). Decoder confidence "
             f"{g('conf')} vs accuracy {g('wacc')} in active windows (ECE {g('ece')}).\n",
             f"**Implementation check.** {g('viol')} rule violations in {g('n_win')} windows (required: 0).\n",
             f"**Held-out DB2, r = {r_main}** (paired difference in team utility, first minus second):"]
    for a, b in (("L2", "L0"), ("L2", "Au"), ("L2", "Bl"), ("L1", "L0"), ("L3", "L0"), ("L4", "L3"), ("L3", "L2")):
        lines.append(f"- {a} - {b}: {g(f'd_{a}_{b}')} {g(f'ci_{a}_{b}')}, d_z = {g(f'dz_{a}_{b}')}")
    lines.append(f"- by context: L2 - L0 = {g('d_L2_L0_right')} (context right) / {g('d_L2_L0_wrong')} (wrong); "
                 f"L3 - L0 = {g('d_L3_L0_right')} / {g('d_L3_L0_wrong')}")
    m = _sel(main_s, db="DB2", r=r_main).groupby("config")[
        ["utility", "success", "harm", "severe", "time_s", "ali_mean", "DRG", "share_select", "override_rate",
         "first_correct"]].mean().reindex(config_names()).rename(index=SHORT)
    lines.append("\nMeans by configuration (held-out DB2):\n\n```\n" + m.round(3).to_string() + "\n```\n")
    lines.append("**Registered hypotheses** (Wilcoxon signed-rank, Holm across H1-H6):")
    for k, v in H.items():
        lines.append(f"- {k} ({v['test']}): p {pval(v['p'])}, Holm threshold "
                     f"{num(v['holm']['threshold'], 4)}, {'SUPPORTED' if v['holm']['reject'] else 'NOT supported'}")
    lines.append("\n**Stress test 1, context reliability** (first r, moving down, with the 95% CI of the "
                 "difference from user-only wholly below 0):")
    lines += [f"- {k}: {g(f'x_r_{k}')}" for k in ("L1", "L2", "L3", "L4", "Bl")]
    lines.append(f"- L3 without R6: {g('x_r_L3x')}")
    lines.append(f"- L3 without R6 minus L2: {g('d_L3x_L2_hi')} {g('ci_L3x_L2_hi')} at r >= 0.9; "
                 f"{g('d_L3x_L2_lo')} {g('ci_L3x_L2_lo')} at r <= 0.6 (H2)")
    lines.append(f"- L3 (with R6) minus L2: {g('d_L3_L2_hi')} {g('ci_L3_L2_hi')} at r >= 0.9; {g('d_L3_L2_lo')} "
                 f"{g('ci_L3_L2_lo')} at r <= 0.6")
    lines.append(f"- what R6 buys at r <= 0.6 (L3 minus L3 without R6): {g('d_R6_lo')} {g('ci_R6_lo')}; "
                 f"at r = {g('r_min')} R6 had moved L3 to L2 on {g('drop_L3_rmin')}% of objects")
    lines.append("\n**Stress test 2, decoder noise** (first SD with the CI wholly below 0):")
    lines += [f"- {k}: {g(f'x_n_{k}')}" for k in ("L1", "L2", "L3", "L4", "Bl")]
    lines.append(f"- user-only utility {g('u_L0_n0')} at SD 0 -> {g('u_L0_nmax')} at SD {g('n_max')}")
    lines.append(f"\n**Stress test 3, DB6 day shift** (day 1 minus later days, n = {g('n_db6')}): L0 "
                 f"{g('drop_L0')} {g('ci_drop_L0')}; L2 {g('drop_L2')} {g('ci_drop_L2')}; L3 {g('drop_L3')} "
                 f"{g('ci_drop_L3')}")
    lines.append(f"\n**Sensitivity** ({g('n_sens')} one-at-a-time variations; sensitivity.csv): sign of L2 - L0 "
                 f"unchanged in {g('sens_sign')}; best level unchanged in {g('sens_best')}")
    lines.append(f"\n**Scenario leg.** {g('scen_pass')}/{g('scen_total')} checks passed; {g('nc_failed')}/"
                 f"{g('nc_total')} negative controls failed as required.")
    # things the authors must check by hand, because the paper's fixed text assumes the full download
    notes = []
    if not mock:
        if (g("n_dev"), g("n_heldout")) != ("30", "10"):
            notes.append(f"This run used {g('n_dev')} development and {g('n_heldout')} held-out DB2 participants. "
                         f"Section IV-E says 30 and 10, and the abstract and Section IV-A describe all 40: edit "
                         f"them, or download the remaining DB2 participants and run again.")
        if g("n_db3") == "0":
            notes.append("DB3 was not found, so H4 is reported as not yet tested and the right panel of Fig. 2 is "
                         "empty. Download DB3 and run again when you can.")
        if "H5" not in H:
            notes.append("DB6 was not found, so H5 (day-to-day shift) is reported as not yet tested. Download DB6 "
                         "and run again when you can.")
        if g("qc_relabel") != "0":
            notes.append(f"{g('qc_relabel')} file(s) had no restimulus/rerepetition; Section IV-A says the "
                         f"relabelled variables were used. Name the exceptions (see qc.csv).")
        if g("viol") != "0":
            notes.append(f"The rule checker found {g('viol')} violations. That is a bug in a policy, not a result: "
                         f"see rule_violations.csv before reporting anything.")
    if not mock:
        notes.append("The outcome-dependent sentences of the abstract, Section V-D, the Discussion and the "
                     "Conclusion were written by the code from these results. Read Section VI once against "
                     "Table V. Outcomes they rest on: " + g("narrative_review"))
        notes.append("The text length changed with the results: open the filled paper and check that the "
                     "Conclusion still ends on page 8.")
        notes.append("The slides and the study guide still hold the numbers of the single-window analysis. "
                     "Update them from presentation_numbers.md (every number on a slide must match the paper).")
    lines.append("\n**Goal belief across windows (Chapter 10).** beta = " + g("b_beta") + ", eps = " + g("b_eps")
                 + ", floor = " + g("b_floor") + " (beta and eps chosen on development participants by "
                 "calibration error). " + g("S_belief"))
    if notes:
        lines.append("\n**CHECK BEFORE SUBMITTING**\n" + "\n".join(f"- {n}" for n in notes))
    with open(os.path.join(out, "results_text.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "paper_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(dict(mock=bool(mock), r_main=r_main, params=params.to_dict(), notes=notes, tokens=T), f,
                  indent=1, ensure_ascii=False)
    write_slide_numbers(out, T, mock)
    from .runreport import console_summary, write_run_report
    T["_selfcheck_ok"] = write_run_report(out, T, params, r_main, mock, H)
    T["_console"] = console_summary(T, mock)
    return T


def write_slide_numbers(out, T, mock):
    """presentation_numbers.md: the numbers each slide of the final talk shows, so the deck can be brought in
    line with the paper after a new run (rubric: every number on a slide must match the final paper)."""
    g = lambda k: T.get(k, NA)                                                      # noqa: E731
    rows = [
        ("6 Result 1", f"{g('scen_pass')} / {g('scen_total')} checks; {g('nc_failed')} / {g('nc_total')} "
                       f"non-conforming policies caught; {g('viol')} violations in {g('n_win')} windows"),
        ("7 Result 2 (bars)", "; ".join(f"{n} {g(f'tu{i}')}" for i, n in enumerate(
            ["L0", "L1", "L2", "L3", "L4", "Blend", "Autonomy-only", "Oracle"]))),
        ("7 Result 2 (cards)", f"L1 - user-only {g('d_L1_L0')} {g('ci_L1_L0')}; harm {g('d_harm_L1')}, time "
                               f"{g('d_time_L1')} s; H3 {g('H3')}, p {g('p_H3')}. L2 - user-only {g('d_L2_L0')} "
                               f"{g('ci_L2_L0')}, d = {g('dz_L2_L0')}"),
        ("8 Result 3", f"H1 {g('H1')}. L2 - autonomy-only {g('d_L2_Au')} {g('ci_L2_Au')}; L2 - blend "
                       f"{g('d_L2_Bl')} {g('ci_L2_Bl')}; confidence {g('conf')} vs accuracy {g('wacc')}, "
                       f"calibration error {g('ece')}; L2 other grasp on {g('sel_L2')}%; blend on {g('sel_Bl')}%; "
                       f"ALI per machine choice: blend {g('ali_Blm')}, L2 {g('ali_L2m')}"),
        ("9 Result 4", f"L3 - user-only: {g('d_L3_L0_right')} context right / {g('d_L3_L0_wrong')} wrong; R6 "
                       f"worth {g('d_R6_lo')} {g('ci_R6_lo')}; L3 without R6 crossover: {g('x_r_L3x')}; user-only "
                       f"under noise {g('u_L0_n0')} -> {g('u_L0_nmax')}"),
        ("10 Scorecard", "; ".join(f"{h} {g(h)} (p {g('p_' + h)})" for h in ("H1", "H2", "H3", "H4", "H5", "H6"))
                         + f". H4: L2 - user-only on DB3 {g('d_L2_L0_db3')} {g('ci_L2_L0_db3')}, rank correlation "
                           f"{g('rho_H4')}. H5: drop at L0 {g('drop_L0')}. H6: DRG {g('drg_L2')} {g('ci_drg_L2')}"),
        ("11 Meaning", f"severe harm {g('sev_L0')}% -> {g('sev_L1')}% (L0 -> L1); R6 worth {g('d_R6_lo')}; L2 -> L3: "
                       f"utility {g('d_L3_L2')}, mean ALI {g('ali_L3_L2')}; best level {g('best_level')}"),
        ("New: belief (Chapter 10)", f"beta {g('b_beta')}, eps {g('b_eps')}. " + g("S_belief")),
    ]
    with open(os.path.join(out, "presentation_numbers.md"), "w", encoding="utf-8") as f:
        f.write(("> MOCK DATA: THESE NUMBERS ARE FAKE AND MUST NOT BE REPORTED\n\n" if mock else "")
                + "# Numbers for the slides (generated; do not edit by hand)\n\n"
                + "\n".join(f"**Slide {a}.** {b}\n" for a, b in rows))
