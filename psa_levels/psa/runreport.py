"""RUN_REPORT.md: every important number of a run, how it was produced, and where to check it.

Written at the end of the analysis step. Part 1 is the process, step by step, with the counts of THIS run read back
from its own files. Part 2 lists each important number with the calculation behind it and the file that holds the
data. Part 3 recomputes a few headline numbers a second way, straight from the object-level log, and says whether
they agree with the numbers that go into the paper. Part 4 is the console log of the run (run_log.txt).

Nothing here is typed in: delete the results folder and this file cannot be written.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from .analysis import SHORT
from .runner import LEVEL_NAMES, config_names

NA = "n/a"

# value name -> (label, how it is computed, where to check it)
SRC_MAIN = "participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz"
HOW = [
    ("Sample and decoder", [
        ("n_heldout", "Held-out DB2 participants", "count of participants in the main run", "split.json; " + SRC_MAIN),
        ("n_obj", "Objects per participant and configuration", "8 grasps x 6 repetitions found in the recordings", SRC_MAIN + ", column n_trials"),
        ("n_db3", "DB3 participants", "count of participants read", SRC_MAIN + ", db = DB3"),
        ("n_db6", "DB6 participants", "count of participants read", "participant_summary_drift.csv"),
        ("acc", "First grasp correct under user-only (%)", "share of objects whose first closed grasp equals the recorded grasp, mean over participants", SRC_MAIN + ", config L0, column first_correct"),
        ("conf", "Mean confidence in active windows", "mean top probability the policy saw, windows with activation at or above theta_a", "main_windows.csv.gz -> column decoder_conf"),
        ("wacc", "Accuracy in active windows", "share of those windows whose top grasp is the recorded grasp", "main_windows.csv.gz -> column decoder_acc"),
        ("ece", "Expected calibration error", "10-bin gap between confidence and accuracy, mean over participants", SRC_MAIN + ", column ece"),
    ]),
    ("Table V: utility by configuration (mean [95% CI])", [
        (f"tu{i}", n, "mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples", "table5_DB2.csv; " + SRC_MAIN + ", column utility")
        for i, n in enumerate(["L0 (user-only)", "L1", "L2", "L3", "L4", "Simple blend", "Autonomy-only", "Oracle"])]),
    ("Paired differences (same participants, same objects)", [
        ("d_L1_L0", "L1 minus user-only, utility", "per-participant difference, then mean; CI in ci_L1_L0", SRC_MAIN),
        ("ci_L1_L0", "  95% CI", "participant bootstrap of the paired differences", SRC_MAIN),
        ("d_L2_L0", "L2 minus user-only, utility", "as above", SRC_MAIN),
        ("ci_L2_L0", "  95% CI", "as above", SRC_MAIN),
        ("dz_L2_L0", "  effect size d_z", "mean difference / SD of the differences", SRC_MAIN),
        ("d_L2_Au", "L2 minus autonomy-only", "as above", SRC_MAIN),
        ("ci_L2_Au", "  95% CI", "as above", SRC_MAIN),
        ("d_L2_Bl", "L2 minus simple blend", "as above", SRC_MAIN),
        ("ci_L2_Bl", "  95% CI", "as above", SRC_MAIN),
        ("d_L3_L0", "L3 minus user-only", "as above", SRC_MAIN),
        ("d_L3_L2", "L3 minus L2", "as above", SRC_MAIN),
        ("d_L4_L3", "L4 minus L3", "as above", SRC_MAIN),
        ("d_harm_L1", "L1 minus user-only, harm", "paired difference in mean harm per object", SRC_MAIN + ", column harm"),
        ("d_time_L1", "L1 minus user-only, time (s)", "paired difference in mean completion time", SRC_MAIN + ", column time_s"),
        ("d_L3_L0_right", "L3 minus user-only, context right", "objects whose simulated cue was right", SRC_MAIN + ", column utility_ctx_right"),
        ("d_L3_L0_wrong", "L3 minus user-only, context wrong", "objects whose simulated cue was wrong", SRC_MAIN + ", column utility_ctx_wrong"),
        ("sel_L2", "L2 closed a grasp other than the user's (% of objects)", "share of objects with a machine choice at selection", SRC_MAIN + ", column share_select"),
        ("ali_L2m", "Mean ALI on L2's machine choices", "ALI averaged over those objects only", SRC_MAIN + ", column ali_machine"),
        ("ali_Blm", "Mean ALI on the blend's machine choices", "as above", SRC_MAIN),
        ("sev_L0", "Severe harm, user-only (% of objects)", "fragile object crushed or wrong grasp closed on it", SRC_MAIN + ", column severe"),
        ("sev_L1", "Severe harm, L1 (%)", "as above", SRC_MAIN),
    ]),
    ("Transfer, drift, reliance", [
        ("d_L2_L0_db3", "L2 minus user-only on DB3", "paired difference, participants with amputation", SRC_MAIN + ", db = DB3"),
        ("ci_L2_L0_db3", "  95% CI", "participant bootstrap", SRC_MAIN),
        ("rho_H4", "Rank correlation of configuration means, DB3 vs DB2", "Spearman over the 8 configurations", "table5_DB2.csv and table5_DB3.csv"),
        ("drop_L0", "Day 1 minus later days, L0 (DB6)", "per-participant mean utility on day 1 minus days 2-5", "participant_summary_drift.csv"),
        ("drop_L2", "Day 1 minus later days, L2", "as above", "participant_summary_drift.csv"),
        ("drop_L3", "Day 1 minus later days, L3", "as above", "participant_summary_drift.csv"),
        ("drg_L2", "DRG at L2", "P(follow | context right) - P(follow | context wrong), disagreement objects only", SRC_MAIN + ", column DRG"),
        ("ci_drg_L2", "  95% CI", "participant bootstrap", SRC_MAIN),
    ]),
    ("Stress tests", [
        ("x_r_L3x", "Reliability at which L3 without R6 falls below user-only", "first r, moving down, whose 95% CI of the paired difference is wholly below 0", "stress_r_vs_user_only.csv"),
        ("x_r_L3", "Same, L3 with R6", "as above", "stress_r_vs_user_only.csv"),
        ("x_r_L2", "Same, L2", "as above", "stress_r_vs_user_only.csv"),
        ("d_R6_lo", "What R6 is worth at r <= 0.6", "L3 minus L3-without-R6, paired, pooled over r <= 0.6", "participant_summary_sweep.csv"),
        ("ci_R6_lo", "  95% CI", "participant bootstrap", "participant_summary_sweep.csv"),
        ("u_L0_n0", "User-only utility without added noise", "mean over participants", "participant_summary_noise.csv"),
        ("u_L0_nmax", "User-only utility at the largest noise", "mean over participants", "participant_summary_noise.csv"),
        ("sens_sign", "Sensitivity: sign of L2 minus user-only unchanged", "count over the one-at-a-time variants", "sensitivity.csv"),
        ("sens_best", "Sensitivity: best level unchanged", "count over the variants", "sensitivity.csv"),
    ]),
    ("Belief across windows (Chapter 10) and its ablation", [
        ("b_beta", "beta (evidence tempering)", "chosen on development participants: lowest calibration error", "params_frozen.json; run_log.txt, line 'tune belief'"),
        ("b_eps", "eps (leak toward uniform)", "chosen with beta", "params_frozen.json"),
        ("pw_acc", "First grasp correct on single windows (%)", "same run with the belief switched off", "participant_summary_perwin.csv"),
        ("pw_ece", "Calibration error on single windows", "as above", "participant_summary_perwin.csv"),
        ("dB_L0", "Belief minus single windows, L0 utility", "paired by participant", "participant_summary_main.csv and participant_summary_perwin.csv"),
        ("dB_L1", "Belief minus single windows, L1 utility", "paired by participant", "same two files"),
        ("dB_L2", "Belief minus single windows, L2 utility", "paired by participant", "same two files"),
    ]),
    ("Review items: calibration, checker on baselines, decoder quality, informative confidence", [
        ("temp_med", "Median temperature (held-out DB2)", "per-participant median of the fitted temperatures", "main_trials.csv.gz, column temp"),
        ("raw_ece", "Calibration error, uncalibrated single windows", "run with temperature scaling and belief off", "participant_summary_raw.csv"),
        ("pw_ece", "Calibration error, temperature-scaled single windows", "run with the belief off", "participant_summary_perwin.csv"),
        ("d_raw_L1_L0", "L1 minus user-only, uncalibrated", "paired by participant", "participant_summary_raw.csv"),
        ("d_pw_L1_L0", "L1 minus user-only, temperature-scaled", "paired by participant", "participant_summary_perwin.csv"),
        ("chk_Bl_total", "Rule violations, simple blend judged as L2", "the rule checker run on a baseline outside the scheme; violations are expected", "rule_check_on_baselines.csv"),
        ("chk_Au_total", "Rule violations, autonomy-only judged as L4", "as above", "rule_check_on_baselines.csv"),
        ("prem_Au", "Autonomy-only started before the user (% of objects)", "share of objects with a false-closure charge", "main_trials.csv.gz, column premature"),
        ("acc_rho", "Spearman correlation: (L2 minus blend) vs first-grasp accuracy", "one point per held-out participant", "l2_minus_blend_vs_accuracy.csv; fig5_l2_minus_blend_vs_accuracy.png"),
        ("inf_L3_L0", "L3 minus user-only with informative context confidence", "sensitivity run: confidence 0.70-0.95 when right, 0.55-0.80 when wrong", "sens_trials.csv.gz, variant 'informative context confidence'"),
        ("frz_L3_L0", "  same with uninformative confidence", "the frozen configuration", "sens_trials.csv.gz, variant 'frozen'"),
        ("ids_heldout", "Held-out DB2 subject numbers", "from the seeded split", "split.json"),
    ]),
    ("Checks of the implementation", [
        ("viol", "Rule violations (must be 0)", "every logged window tested against R1-R9", "rule_violations.csv"),
        ("n_win", "Windows checked", "sum over all runs", "rule_violations.csv, column windows"),
        ("scen_pass", "Scenario checks passed", "log equals the prediction written in advance", "scenarios.csv"),
        ("scen_total", "Scenario checks in total", "15 scenarios x the levels each applies to", "scenarios.csv"),
        ("nc_failed", "Non-conforming policies caught", "negative controls that failed, as they must", "scenarios.csv, ids NC1-NC3"),
    ]),
]


def _read(out, name):
    p = os.path.join(out, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _process(out, T, params, r_main, mock):
    g = lambda k: T.get(k, NA)                                                      # noqa: E731
    with open(os.path.join(out, "params_frozen.json")) as f:
        fz = json.load(f)
    split = {}
    if os.path.exists(os.path.join(out, "split.json")):
        with open(os.path.join(out, "split.json")) as f:
            split = json.load(f)
    rv = _read(out, "rule_violations.csv")
    runs = "; ".join(f"{k}: {int(v):,} windows" for k, v in rv.groupby("run").windows.sum().items()) if rv is not None else NA
    src = ("the MOCK decoder (synthetic posteriors, no recordings)" if mock else
           "the Ninapro .mat files (DB2, DB3 and, if present, DB6)")
    L = ["## 1. How the numbers were made, step by step\n",
         f"1. **Read the data.** Source: {src}. Kept: 8 grasps of Exercise 2, 6 repetitions each. "
         f"Quality checks removed {g('qc_ch_db2')} channels in DB2, {g('qc_ch_db3')} in DB3 and {g('qc_ch_db6')} in "
         f"DB6; details in qc.csv.",
         f"2. **Split by participant.** Seed {split.get('seed', fz.get('seed'))}: "
         f"{len(split.get('development', fz.get('development_participants', [])))} development participants (tuning "
         f"only) and {len(split.get('held_out', []))} held-out participants (reported). The lists are in split.json.",
         "3. **Decoder.** MOCK RUN: no decoder was trained; the grasp probabilities are synthetic." if mock else
         "3. **Train the decoder (machine learning).** Per participant: 200 ms windows, four time-domain features "
         "per channel, z-scored, then linear discriminant analysis with 10% shrinkage. Leave-one-repetition-out: "
         "the repetition being decoded is never in the training set. The output is then temperature-scaled: the "
         "temperature is fitted on one training repetition held out from an inner decoder, never on the "
         "repetition being decoded. (`psa/ninapro.py`)",
         f"4. **Carry a belief across windows.** " + (
             f"Each window's decoder output updates a belief over the 8 grasps by Bayes' rule (beta = {params.beta:g}, "
             f"eps = {params.eps:g}, floor = {params.b_floor:g}); windows at rest do not update it. "
             f"(`psa/belief.py`)" if params.belief else "Switched off in this run: policies act on single windows."),
         f"5. **Tune on development participants only.** theta_a = {params.theta_a:g} by highest user-only utility; "
         f"beta and eps by lowest calibration error. Frozen at {fz.get('frozen_at', NA)} in params_frozen.json before "
         f"any held-out run. The scores of every candidate are in run_log.txt (lines starting 'tune').",
         f"6. **Replay every object through every configuration.** Each recorded repetition is one object. The "
         f"policy (`psa/policies.py`, `psa/baselines.py`) receives, window by window, the belief, the activation and "
         f"a simulated scene cue (right with probability r = {r_main} in the main run), and returns the four "
         f"decisions with their tags. The task simulator (`psa/task.py`) scores success, time and harm; a grasp "
         f"started with no user activation is charged as a false closure. Every "
         f"window and every object is written to a log. Windows logged: {runs}.",
         "7. **Summarize by participant.** `psa/metrics.py` turns the logs into one row per participant and "
         "configuration (participant_summary_*.csv).",
         "8. **Statistics.** `psa/stats.py`: paired differences by participant, 10,000-resample participant bootstrap "
         "for 95% CIs, Wilcoxon signed-rank tests, Holm correction across the six registered hypotheses "
         "(hypotheses.csv).",
         "9. **Check the rules.** `psa/rules.py` tests every logged window against R1-R9 (rule_violations.csv).",
         "10. **Scenario leg.** `psa/scenarios.py` runs 15 hand-written situations whose expected log lines were "
         "fixed in advance, plus 3 policies that must fail (scenarios.csv).",
         "11. **Write the outputs.** Tables, figures, paper_numbers.json (what `fill_paper.py` puts into the paper), "
         "presentation_numbers.md and this report.\n",
         "**Simulated, not recorded:** the scene cue, which objects are fragile, and the user's force and release "
         "commands (seeded random draws). **Fixed settings, not results** (Table III of the paper): "
         + ", ".join(f"{k} = {v}" for k, v in params.to_dict().items()) + ".\n"]
    return L


def _decoder_table(out):
    s = _read(out, "participant_summary_main.csv")
    if s is None:
        return []
    d = s[(s.config == LEVEL_NAMES[0]) & (s.db == "DB2")].sort_values("participant")
    if not len(d):
        return []
    t = d[["participant", "n_trials", "first_correct", "decoder_acc", "decoder_conf", "ece", "utility"]].copy()
    t.columns = ["participant", "objects", "first grasp correct", "window accuracy", "confidence", "ECE",
                 "user-only utility"]
    return ["### The decoder, participant by participant (held-out DB2, user-only)\n",
            "```\n" + t.round(3).to_string(index=False) + "\n```\n"]


def _selfcheck(out, T, r_main):
    """Recompute headline numbers from the object-level log, without metrics.py or report.py."""
    p = os.path.join(out, "main_trials.csv.gz")
    if not os.path.exists(p):
        return ["## 3. Independent recomputation\n", "main_trials.csv.gz not found.\n"], True
    t = pd.read_csv(p)
    t = t[(t.db == "DB2") & (np.isclose(t.r, r_main))]
    by = t.groupby(["config", "participant"]).utility.mean().unstack(0)
    rows, ok = [], True
    names = config_names()

    def check(label, value, token):
        nonlocal ok
        want = str(T.get(token, NA)).replace("−", "-").replace("+", "").split(" ")[0]
        try:
            same = abs(float(want) - value) < 0.006 if "." in want and len(want.split(".")[1]) <= 2 else \
                abs(float(want) - value) < 0.0006
        except ValueError:
            same = False
        ok = ok and same
        rows.append(f"| {label} | {value:+.3f} | {T.get(token, NA)} | {'agrees' if same else 'DIFFERS'} |")
    for i, c in enumerate(names):
        if c in by:
            check(f"Mean utility, {SHORT.get(c, c)}", float(by[c].mean()), f"tu{i}")
    for a, b, tok in ((LEVEL_NAMES[1], LEVEL_NAMES[0], "d_L1_L0"), (LEVEL_NAMES[2], LEVEL_NAMES[0], "d_L2_L0"),
                      (LEVEL_NAMES[2], "Autonomy-only", "d_L2_Au"), (LEVEL_NAMES[2], "Simple blend", "d_L2_Bl")):
        if a in by and b in by:
            check(f"{SHORT.get(a, a)} minus {SHORT.get(b, b)}", float((by[a] - by[b]).mean()), tok)
    L = ["## 3. Independent recomputation\n",
         "These lines recompute headline numbers a second way: straight from the object-level log "
         "(main_trials.csv.gz), mean per participant, then mean over participants. They do not use the code that "
         "writes the paper's numbers.\n",
         "| Number | Recomputed from the log | In paper_numbers.json | |", "| --- | --- | --- | --- |"] + rows
    L.append("\n**Result: " + ("every recomputed number agrees.**" if ok else
                               "AT LEAST ONE NUMBER DIFFERS. Do not submit until this is resolved.**") + "\n")
    L.append("To do the same by hand:\n\n```python\nimport pandas as pd\nt = pd.read_csv('results/main_trials.csv.gz')\n"
             "t = t[(t.db == 'DB2') & (t.r == " + str(r_main) + ")]\n"
             "by = t.groupby(['config', 'participant']).utility.mean().unstack(0)\n"
             "print(by.mean())                                   # Table V, utility column\n"
             f"print((by['{LEVEL_NAMES[1]}'] - by['{LEVEL_NAMES[0]}']).mean())   # L1 minus user-only\n```\n")
    return L, ok


def write_run_report(out, T, params, r_main, mock, H):
    g = lambda k: T.get(k, NA)                                                      # noqa: E731
    L = [("> MOCK DATA: THESE NUMBERS ARE FAKE AND MUST NOT BE REPORTED\n\n" if mock else "")
         + "# Run report: every important number and how it was made\n",
         f"Written {time.strftime('%Y-%m-%d %H:%M')} by `run_all.py` from the files in this folder. "
         f"Data source: {'MOCK decoder (fake)' if mock else 'Ninapro recordings'}. Nothing in this report is typed "
         f"in: each value is computed from the logs of this run.\n"]
    L += _process(out, T, params, r_main, mock)
    L += _decoder_table(out)
    L.append("## 2. Every important number, how it is computed, and where to check it\n")
    for title, items in HOW:
        L += [f"### {title}\n", "| Number | Value | How it is computed | Where to check |", "| --- | --- | --- | --- |"]
        L += [f"| {lab} | **{g(k)}** | {how} | {src} |" for k, lab, how, src in items if g(k) != NA]
        L.append("")
    L += ["### The six registered hypotheses\n", "| | Test | p | Holm threshold | Result |", "| --- | --- | --- | --- | --- |"]
    for k, v in H.items():
        L.append(f"| {k} | {v['test']} | {v['p']:.4f} | {v['holm']['threshold']:.4f} | "
                 f"{'supported' if v['holm']['reject'] else 'not supported'} |")
    L.append("\nSource: hypotheses.csv. Wilcoxon signed-rank on the per-participant values.\n")
    chk, ok = _selfcheck(out, T, r_main)
    L += chk
    log = os.path.join(out, "run_log.txt")
    L.append("## 4. What the run printed (run_log.txt)\n")
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            tail = f.read().splitlines()[-120:]
        L.append("```\n" + "\n".join(tail) + "\n```\n")
    else:
        L.append("run_log.txt not found (the analysis step was run on logs made by an older version).\n")
    with open(os.path.join(out, "RUN_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return ok


def console_summary(T, mock):
    """The important numbers, printed at the end of the run."""
    g = lambda k: T.get(k, NA)                                                      # noqa: E731
    rows = [("" if not mock else "MOCK DATA - FAKE NUMBERS - DO NOT REPORT"),
            "=" * 78, "IMPORTANT NUMBERS OF THIS RUN (full list with sources: RUN_REPORT.md)", "=" * 78,
            f"Participants: {g('n_heldout')} held-out DB2, {g('n_db3')} DB3, {g('n_db6')} DB6; "
            f"{g('n_obj')} objects each per configuration",
            f"Decoder: first grasp correct {g('acc')}%; confidence {g('conf')} vs accuracy {g('wacc')}; ECE {g('ece')}",
            f"Belief: beta {g('b_beta')}, eps {g('b_eps')}",
            "Utility per object, mean [95% CI]:"]
    rows += [f"  {n:<15s} {g(f'tu{i}')}" for i, n in enumerate(
        ["L0 user-only", "L1", "L2", "L3", "L4", "Simple blend", "Autonomy-only", "Oracle"])]
    rows += [f"L1 - user-only: {g('d_L1_L0')} {g('ci_L1_L0')}    L2 - user-only: {g('d_L2_L0')} {g('ci_L2_L0')}",
             f"L2 - autonomy-only: {g('d_L2_Au')} {g('ci_L2_Au')}    L2 - blend: {g('d_L2_Bl')} {g('ci_L2_Bl')}",
             f"L3 - user-only, context right / wrong: {g('d_L3_L0_right')} / {g('d_L3_L0_wrong')}    "
             f"R6 worth: {g('d_R6_lo')} {g('ci_R6_lo')}",
             "Hypotheses: " + "; ".join(f"{h} {g(h)} (p {g('p_' + h)})" for h in ("H1", "H2", "H3", "H4", "H5", "H6")),
             f"Rule violations: {g('viol')} in {g('n_win')} windows    Scenario checks: {g('scen_pass')}/"
             f"{g('scen_total')}    Negative controls caught: {g('nc_failed')}/{g('nc_total')}", "=" * 78]
    return "\n".join(r for r in rows if r)
