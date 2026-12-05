"""Analysis: rule checks, participant summaries, H1-H6, Table V, Figs. 3-4, stress-test crossovers,
sensitivity, and the auto-written results files (results_text.md, paper_numbers.json)."""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats as st

from . import stats as S
from . import style
from .interface import Params
from .metrics import participant_summary
from .rules import check_all
from .runner import ABLATION, LEVEL_NAMES, config_names

L = LEVEL_NAMES
SHORT = style.SHORT
BOOL_COLS = ("initiate", "release", "hold", "override_fired", "force_override_fired", "level_change_cue",
             "level_change_by_user", "user_release", "release_cue")


def load(out_dir, name, windows=True):
    t = pd.read_csv(os.path.join(out_dir, f"{name}_trials.csv.gz"))
    if not windows:
        return None, t
    w = pd.read_csv(os.path.join(out_dir, f"{name}_windows.csv.gz"), low_memory=False)
    for c in BOOL_COLS:
        if c in w:
            w[c] = w[c].fillna(False).astype(bool)
    return w, t


def rule_report(w: pd.DataFrame, p: Params, run: str) -> pd.DataFrame:
    keys = [k for k in ("config", "db", "r", "session", "noise") if k in w.columns]
    rows = []
    for k, g in w.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        sel = dict(zip(keys, k))
        if sel["config"] not in L.values():
            continue                                    # the baselines are outside the scheme
        counts = check_all(g, p)
        rows.append(dict(run=run, **sel, windows=len(g), **counts, total=sum(counts.values())))
    return pd.DataFrame(rows)


def baseline_rule_check(w: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Can the checker fail on real data? The two baselines that are outside the scheme are judged as if they
    were levels: the simple blend as L2 (it may leave the feasible set: R2) and autonomy-only as L4 (it starts
    without activation: R1; its tags are not the user's: R2). Violations are EXPECTED here."""
    rows = []
    for cfg, lvl in (("Simple blend", 2), ("Autonomy-only", 4)):
        g = w[(w.config == cfg) & (w.db == "DB2")]
        if not len(g):
            continue
        g = g.assign(level_active=lvl, level_configured=lvl)
        keys = [k for k in ("participant", "session", "trial") if k in g.columns]
        g = g.sort_values(keys + ["window"])
        g["activation_prev"] = g.groupby(keys).activation.shift(1).fillna(0.0)   # the baselines do not log it
        counts = check_all(g, p)
        rows.append(dict(config=cfg, judged_as=f"L{lvl}", windows=len(g), objects=int(g.initiate.sum()),
                         **counts, total=sum(counts.values())))
    return pd.DataFrame(rows)


def accuracy_link(main_s, out_dir, r_main, mock=False):
    """Does the ranking of L2 and the simple blend depend on how good the participant's decoder is? One point
    per held-out participant: (L2 - blend) utility against first-grasp accuracy under user-only control."""
    from scipy.stats import spearmanr
    d = _sel(main_s, db="DB2", r=r_main)
    acc = d[d.config == L[0]].set_index("participant").first_correct
    diff = (d[d.config == L[2]].set_index("participant").utility
            - d[d.config == "Simple blend"].set_index("participant").utility).dropna()
    idx = acc.index.intersection(diff.index)
    if len(idx) < 4:
        return None
    acc, diff = acc[idx], diff[idx]
    rho, pv = spearmanr(acc.values, diff.values)
    pd.DataFrame(dict(participant=idx, first_grasp_accuracy=acc.values, L2_minus_blend=diff.values)).to_csv(
        os.path.join(out_dir, "l2_minus_blend_vs_accuracy.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=200)
        ax.axhline(0, color="#888", lw=0.8)
        ax.scatter(100 * acc.values, diff.values, s=28, color="#1F5FBF", zorder=3)
        ax.set_xlabel("First grasp correct under user-only (%)")
        ax.set_ylabel("L2 minus simple blend (utility)")
        ax.set_title(("MOCK DATA. " if mock else "") + f"Spearman rho = {rho:.2f}, n = {len(idx)}", fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig5_l2_minus_blend_vs_accuracy.png"))
        plt.close(fig)
    except Exception:                                   # the numbers do not depend on the picture
        pass
    best = acc.idxmax()
    return dict(rho=float(rho), p=float(pv), n=int(len(idx)), n_pos=int((diff > 0).sum()),
                best_acc=float(acc[best]), best_diff=float(diff[best]))


def _sel(summ, **sel):
    d = summ
    for k, v in sel.items():
        d = d[np.isclose(d[k], v)] if isinstance(v, float) else d[d[k] == v]
    return d


def _vec(summ, cfg, col, **sel):
    return _sel(summ[summ.config == cfg], **sel).set_index("participant")[col]


def pair(summ, a, b, col="utility", alternative="two-sided", **sel):
    """Paired comparison a minus b across participants (mean difference, 95% CI, Wilcoxon p, d_z)."""
    x, y = _vec(summ, a, col, **sel), _vec(summ, b, col, **sel)
    idx = x.index.intersection(y.index)
    return S.paired_test(x[idx].values, y[idx].values, alternative=alternative)


def _band(sweep_s, lo=None, hi=None):
    d = sweep_s
    if lo is not None:
        d = d[d.r >= lo - 1e-9]
    if hi is not None:
        d = d[d.r <= hi + 1e-9]
    return d.groupby(["config", "participant"]).utility.mean().reset_index()


def hypotheses(main_s, sweep_s, drift_s, r_main=0.8):
    """The six registered hypotheses (paper Section IV-E). Multi-part hypotheses pass only if every part
    passes, so the largest part p-value is carried into the Holm correction."""
    H = {}
    db2 = dict(db="DB2", r=r_main)
    a = pair(main_s, L[2], L[0], alternative="greater", **db2)
    b = pair(main_s, L[2], "Autonomy-only", alternative="greater", **db2)
    H["H1"] = dict(test="L2 > user-only and L2 > autonomy-only (utility, r = 0.8)", p=max(a["p"], b["p"]),
                   parts=[a, b])
    if sweep_s is not None and len(sweep_s) and (sweep_s.config == ABLATION).any():
        hi, lo = _band(sweep_s, lo=0.9), _band(sweep_s, hi=0.6)
        parts = [pair(hi, ABLATION, L[2], alternative="greater"), pair(lo, L[2], ABLATION, alternative="greater")]
        H["H2"] = dict(test="with R6 disabled: L3 > L2 at r >= 0.9 and L3 < L2 at r <= 0.6",
                       p=max(t["p"] for t in parts), parts=parts)
    h = pair(main_s, L[1], L[0], "harm", alternative="less", **db2)
    t = pair(main_s, L[1], L[0], "time_s", alternative="greater", **db2)
    H["H3"] = dict(test="L1 harm < L0 and L1 time > L0", p=max(h["p"], t["p"]), parts=[h, t])
    m2 = _sel(main_s, db="DB2", r=r_main).groupby("config").utility.mean()
    m3 = _sel(main_s, db="DB3", r=r_main).groupby("config").utility.mean()
    idx = m2.index.intersection(m3.index)
    if len(idx) > 2:
        rho, p4 = st.spearmanr(m2[idx], m3[idx], alternative="greater")
        H["H4"] = dict(test="Spearman(DB2 configuration means, DB3 means) > 0", p=float(p4), rho=float(rho),
                       parts=[])
    if drift_s is not None and len(drift_s) and drift_s.session.nunique() > 1:
        first = sorted(drift_s.session.unique())[0]
        d1 = drift_s[drift_s.session == first].groupby(["config", "participant"]).utility.mean()
        dl = drift_s[drift_s.session != first].groupby(["config", "participant"]).utility.mean()
        drop = (d1 - dl).rename("utility").reset_index().dropna()
        parts = [pair(drop, L[0], L[k], alternative="greater") for k in (2, 3)]
        H["H5"] = dict(test="utility drop day 1 -> later days: L0 > L2 and L0 > L3", p=max(x["p"] for x in parts),
                       parts=parts, drop=drop)
    x = S.one_sample_test(_vec(main_s, L[2], "DRG", **db2).values)
    H["H6"] = dict(test="DRG at L2 > 0 (r = 0.8)", p=x["p"], parts=[x])
    holm = S.holm({k: v["p"] for k, v in H.items()}, m=6)        # six registered hypotheses
    for k in H:
        H[k]["holm"] = holm[k]
    return H


def table5(summ, db, r=0.8):
    rows = []
    for c in config_names():
        d = _sel(summ[summ.config == c], db=db, r=r)
        if d.empty:
            continue
        lo, hi = S.bootstrap_ci(d.utility.values)
        rows.append(dict(Configuration=c, **{
            "Team utility [95% CI]": f"{d.utility.mean():.3f} [{lo:.3f}, {hi:.3f}]",
            "Success": f"{d.success.mean():.3f}", "Harm": f"{d.harm.mean():.3f}",
            "Time (s)": f"{d.time_s.mean():.2f}", "Override (%)": f"{100 * d.override_rate.mean():.0f}",
            "Severe harm (%)": f"{100 * d.severe.mean():.1f}",
            "ALI": f"{d.ali_mean.mean():.3f}", "DRG": f"{d.DRG.mean():.3f}",
            "n": int(d.participant.nunique())}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- figures
def _mock_mark(fig, mock):
    if mock:
        fig.text(0.5, 0.5, "MOCK DATA\nNOT RESULTS", ha="center", va="center", fontsize=20, color="#b9b8b2",
                 alpha=0.55, rotation=18, zorder=0)


def fig_levels(main_s, out_dir, r_main=0.8, mock=False):
    """Fig. 3: team utility per configuration, participant dots, mean and 95% CI; DB2 held-out and DB3."""
    plt = style.apply()
    cfgs = config_names()
    fig, axs = plt.subplots(1, 2, figsize=style.FIG2_SIZE, sharey=True)
    for ax, db, title in zip(axs, ("DB2", "DB3"), ("DB2 held-out", "DB3 transradial")):
        d = _sel(main_s, db=db, r=r_main)
        for j, c in enumerate(cfgs):
            s = SHORT[c]
            v = d[d.config == c].sort_values("participant").utility.dropna().values
            if len(v) == 0:
                continue
            xj = j + (np.linspace(-0.24, 0.24, len(v)) if len(v) > 1 else np.zeros(1))
            ax.scatter(xj, v, s=3.5, color="#b9b8b2", linewidths=0, zorder=2)
            lo, hi = S.bootstrap_ci(v)
            if np.isfinite(lo):
                ax.plot([j, j], [lo, hi], color=style.COLOR[s], linewidth=1.6, solid_capstyle="round", zorder=3)
            ax.plot([j], [v.mean()], marker=style.MARKER[s], color=style.COLOR[s],
                    markersize=7.5 if s == "Oracle" else 5.2, markeredgecolor="white", markeredgewidth=0.7,
                    linestyle="none", zorder=4)
        ax.axvline(4.5, color=style.GRID, linewidth=0.8, zorder=1)
        ax.axhline(0, color=style.MUTED, linewidth=0.6, zorder=1)
        ax.set_xticks(range(len(cfgs)), [SHORT[c] for c in cfgs], rotation=90)
        ax.set_xlim(-0.6, len(cfgs) - 0.4)
        n = d.participant.nunique()
        ax.set_title(f"{title} (n = {n})" if n else title, loc="left")
        if not n:
            ax.text(0.5, 0.5, f"{db}: not yet run", transform=ax.transAxes, ha="center", va="center",
                    fontsize=6.5, color=style.MUTED)
    axs[0].set_ylabel("Team utility per object")
    _mock_mark(fig, mock)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.895, bottom=0.225, wspace=0.08)
    fig.savefig(os.path.join(out_dir, "fig3_levels_vs_baselines.png"))
    plt.close(fig)


def fig_stress(xr, xn, out_dir, mock=False):
    """Fig. 4: paired utility difference from user-only (mean, 95% CI) against (a) context reliability and
    (b) injected decoder error. Below zero = worse than user-only."""
    plt = style.apply()
    fig, axs = plt.subplots(1, 2, figsize=style.FIG3_SIZE, sharey=True)
    # every configuration except user-only, which is the zero line: the levels, the blend, the ablation and the
    # two reference baselines (autonomy-only, oracle), so that all three baselines are in the figure
    series = [L[1], L[2], L[3], L[4], "Simple blend", ABLATION, "Autonomy-only", "Oracle"]
    panels = ((xr, "r", "Context reliability r", "(a)"), (xn, "noise", "Decoder noise SD", "(b)"))
    for ax, (df, var, xlabel, tag) in zip(axs, panels):
        ax.axhline(0, color=style.INK, linewidth=0.7, zorder=1)
        if df is not None and len(df):
            xs = sorted(df[var].unique())
            step = min(np.diff(xs)) if len(xs) > 1 else 1.0
            for i, c in enumerate(series):
                s = SHORT[c]
                d = df[df.config == c].sort_values(var)
                if d.empty:
                    continue
                ablation = c == ABLATION
                ref = c in ("Autonomy-only", "Oracle")
                x = d[var].values + (i - 3.5) * 0.03 * step
                ax.errorbar(x, d["diff"].values, yerr=[d["diff"] - d.ci_lo, d.ci_hi - d["diff"]],
                            color=style.COLOR[s], linewidth=1.0 if (ablation or ref) else 1.4,
                            linestyle=style.LINESTYLE[s],
                            marker=style.MARKER[s], markersize=5.2 if s == "Oracle" else 4.2, markeredgewidth=0.6,
                            markerfacecolor="white" if ablation else style.COLOR[s],
                            markeredgecolor=style.COLOR[s] if ablation else "white",
                            elinewidth=0.7, capsize=0, label=s, zorder=2 if ablation else 3)
            ax.set_xticks(xs, ["" if (k and v - xs[k - 1] < 0.15 * (xs[-1] - xs[0])) else f"{v:g}"
                               for k, v in enumerate(xs)])
            ax.text(0.03, 0.03, "0 = user-only", transform=ax.transAxes, fontsize=6, color=style.MUTED)
        ax.set_xlabel(xlabel)
        ax.set_title(tag, loc="left")
    axs[0].set_ylabel("Utility minus user-only")
    h, lab = axs[0].get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc="upper center", ncol=4, handlelength=2.4, columnspacing=0.9, labelspacing=0.25,
                   handletextpad=0.5, bbox_to_anchor=(0.56, 1.01))
    _mock_mark(fig, mock)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.765, bottom=0.17, wspace=0.08)
    fig.savefig(os.path.join(out_dir, "fig4_stress_tests.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------------------- stress tests
def crossovers(summ, var):
    """Per configuration and value of `var`: paired utility difference from user-only with its 95% CI."""
    rows = []
    if summ is None or not len(summ):
        return pd.DataFrame()
    for c in [L[1], L[2], L[3], L[4], "Simple blend", "Autonomy-only", "Oracle", ABLATION]:
        for v in sorted(summ[var].unique()):
            s = summ[np.isclose(summ[var], v)]
            x = s[s.config == c].set_index("participant").utility
            y = s[s.config == L[0]].set_index("participant").utility
            idx = x.index.intersection(y.index)
            if len(idx) == 0:
                continue
            t = S.paired_test(x[idx].values, y[idx].values, alternative="two-sided")
            rows.append(dict(config=c, **{var: v}, diff=t["mean_diff"], ci_lo=t["ci_lo"], ci_hi=t["ci_hi"],
                             dz=t["dz"], n=t["n"], below_user_only=bool(t["ci_hi"] < 0)))
    return pd.DataFrame(rows)


def crossover_point(df, var, config, harder="low"):
    """First value of `var`, moving toward harder conditions (lower r or higher noise), at which `config`
    lies below user-only with its 95% CI wholly below zero. None = never in the tested range."""
    if df is None or not len(df):
        return None
    hit = df[(df.config == config) & df.below_user_only]
    if hit.empty:
        return None
    return float(hit[var].max() if harder == "low" else hit[var].min())


def sensitivity(out_dir):
    """One-at-a-time sensitivity (sens_trials.csv.gz): does the level comparison survive other design values?"""
    path = os.path.join(out_dir, "sens_trials.csv.gz")
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path)
    m = t.groupby(["variant", "config", "participant"]).utility.mean().reset_index()
    rows = []
    for var, g in m.groupby("variant", sort=False):
        means = g.groupby("config").utility.mean()
        x = g[g.config == L[2]].set_index("participant").utility
        y = g[g.config == L[0]].set_index("participant").utility
        idx = x.index.intersection(y.index)
        tt = S.paired_test(x[idx].values, y[idx].values, alternative="two-sided")
        rows.append(dict(variant=var, **{SHORT[c]: float(means.get(c, np.nan)) for c in [L[k] for k in range(5)]},
                         best=SHORT[means.idxmax()], d_L2_L0=tt["mean_diff"], ci_lo=tt["ci_lo"], ci_hi=tt["ci_hi"]))
    df = pd.DataFrame(rows)
    base = df[df.variant == "frozen"].iloc[0]
    df["same_sign"] = np.sign(df.d_L2_L0) == np.sign(base.d_L2_L0)
    df["same_best"] = df.best == base.best
    df.to_csv(os.path.join(out_dir, "sensitivity.csv"), index=False)
    return df


# ---------------------------------------------------------------------------------------- driver
def analyze(out_dir, params: Params, r_main=0.8, mock=False, log=print):
    w, t = load(out_dir, "main")
    rules = [rule_report(w, params, "main")]
    main_s = participant_summary(w, t, params.theta_a)
    sweep_s = drift_s = noise_s = perwin_s = raw_s = None
    base_chk = baseline_rule_check(w, params)
    base_chk.to_csv(os.path.join(out_dir, "rule_check_on_baselines.csv"), index=False)
    del w
    if os.path.exists(os.path.join(out_dir, "raw_trials.csv.gz")):
        w, t = load(out_dir, "raw")
        rules.append(rule_report(w, replace(params, belief=False), "raw"))
        raw_s = participant_summary(w, t, params.theta_a)
        del w
    if os.path.exists(os.path.join(out_dir, "perwin_trials.csv.gz")):
        w, t = load(out_dir, "perwin")
        rules.append(rule_report(w, replace(params, belief=False), "perwin"))
        perwin_s = participant_summary(w, t, params.theta_a)
        del w
    if os.path.exists(os.path.join(out_dir, "sweep_trials.csv.gz")):
        w, t = load(out_dir, "sweep")
        rules.append(rule_report(w, params, "sweep"))
        sweep_s = participant_summary(w, t, params.theta_a)
        del w
    if os.path.exists(os.path.join(out_dir, "drift_trials.csv.gz")):
        w, t = load(out_dir, "drift")
        rules.append(rule_report(w, params, "drift"))
        drift_s = participant_summary(w, t, params.theta_a)
        del w
    if os.path.exists(os.path.join(out_dir, "noise_trials.csv.gz")):
        w, t = load(out_dir, "noise")
        rules.append(rule_report(w, params, "noise"))
        noise_s = participant_summary(w, t, params.theta_a)
        del w
    rules = pd.concat(rules, ignore_index=True)
    rules.to_csv(os.path.join(out_dir, "rule_violations.csv"), index=False)
    for name, s in (("main", main_s), ("sweep", sweep_s), ("drift", drift_s), ("noise", noise_s), ("perwin", perwin_s),
                    ("raw", raw_s)):
        if s is not None:
            s.to_csv(os.path.join(out_dir, f"participant_summary_{name}.csv"), index=False)
    for db in ("DB2", "DB3"):
        table5(main_s, db, r_main).to_csv(os.path.join(out_dir, f"table5_{db}.csv"), index=False)
    H = hypotheses(main_s, sweep_s, drift_s, r_main)
    hrows = [dict(hypothesis=k, test=v["test"], p=v["p"], holm_threshold=v["holm"]["threshold"],
                  supported=v["holm"]["reject"]) for k, v in H.items()]
    pd.DataFrame(hrows).to_csv(os.path.join(out_dir, "hypotheses.csv"), index=False)
    xr, xn = crossovers(sweep_s, "r"), crossovers(noise_s, "noise")
    if len(xr):
        xr.to_csv(os.path.join(out_dir, "stress_r_vs_user_only.csv"), index=False)
    if len(xn):
        xn.to_csv(os.path.join(out_dir, "stress_noise_vs_user_only.csv"), index=False)
    fig_levels(main_s, out_dir, r_main, mock=mock)
    fig_stress(xr, xn, out_dir, mock=mock)
    sens = sensitivity(out_dir)
    from .report import write_results
    T = write_results(out_dir, main_s, sweep_s, drift_s, noise_s, H, rules, xr, xn, sens, params, r_main, mock,
                      perwin_s=perwin_s, raw_s=raw_s, base_chk=base_chk,
                      acc_link=accuracy_link(main_s, out_dir, r_main, mock))
    log(f"  rule violations (must be 0): {int(rules.total.sum())} in {int(rules.windows.sum())} windows")
    log(pd.DataFrame(hrows)[["hypothesis", "p", "supported"]].to_string(index=False))
    if isinstance(T, dict):
        log(T.get("_console", ""))
        log("Independent recomputation from the object-level log: "
            + ("every number agrees" if T.get("_selfcheck_ok") else "A NUMBER DIFFERS - see RUN_REPORT.md, part 3"))
        log(f"Full list of numbers, how each is computed and where to check it: {os.path.join(out_dir, 'RUN_REPORT.md')}")
    return rules, main_s, H
