# Run report: every important number and how it was made

Written 2026-12-04 09:33 by `run_all.py` from the files in this folder. Data source: Ninapro recordings. Nothing in this report is typed in: each value is computed from the logs of this run.

## 1. How the numbers were made, step by step

1. **Read the data.** Source: the Ninapro .mat files (DB2, DB3 and, if present, DB6). Kept: 8 grasps of Exercise 2, 6 repetitions each. Quality checks removed 0 channels in DB2, 4 in DB3 and 22 in DB6; details in qc.csv.
2. **Split by participant.** Seed 519: 30 development participants (tuning only) and 10 held-out participants (reported). The lists are in split.json.
3. **Train the decoder (machine learning).** Per participant: 200 ms windows, four time-domain features per channel, z-scored, then linear discriminant analysis with 10% shrinkage. Leave-one-repetition-out: the repetition being decoded is never in the training set. The output is then temperature-scaled: the temperature is fitted on one training repetition held out from an inner decoder, never on the repetition being decoded. (`psa/ninapro.py`)
4. **Carry a belief across windows.** Each window's decoder output updates a belief over the 8 grasps by Bayes' rule (beta = 0.5, eps = 0.1, floor = 0.01); windows at rest do not update it. (`psa/belief.py`)
5. **Tune on development participants only.** theta_a = 0.2 by highest user-only utility; beta and eps by lowest calibration error. Frozen at 2026-11-29T09:30:55 in params_frozen.json before any held-out run. The scores of every candidate are in run_log.txt (lines starting 'tune').
6. **Replay every object through every configuration.** Each recorded repetition is one object. The policy (`psa/policies.py`, `psa/baselines.py`) receives, window by window, the belief, the activation and a simulated scene cue (right with probability r = 0.8 in the main run), and returns the four decisions with their tags. The task simulator (`psa/task.py`) scores success, time and harm; a grasp started with no user activation is charged as a false closure. Every window and every object is written to a log. Windows logged: drift: 989,988 windows; main: 84,312 windows; noise: 155,408 windows; perwin: 37,679 windows; raw: 36,348 windows; sweep: 225,003 windows.
7. **Summarize by participant.** `psa/metrics.py` turns the logs into one row per participant and configuration (participant_summary_*.csv).
8. **Statistics.** `psa/stats.py`: paired differences by participant, 10,000-resample participant bootstrap for 95% CIs, Wilcoxon signed-rank tests, Holm correction across the six registered hypotheses (hypotheses.csv).
9. **Check the rules.** `psa/rules.py` tests every logged window against R1-R9 (rule_violations.csv).
10. **Scenario leg.** `psa/scenarios.py` runs 15 hand-written situations whose expected log lines were fixed in advance, plus 3 policies that must fail (scenarios.csv).
11. **Write the outputs.** Tables, figures, paper_numbers.json (what `fill_paper.py` puts into the paper), presentation_numbers.md and this report.

**Simulated, not recorded:** the scene cue, which objects are fragile, and the user's force and release commands (seeded random draws). **Fixed settings, not results** (Table III of the paper): theta_a = 0.2, tau = 0.1, theta_o = 0.6, k_o = 2, T_h = 5, rho_min = 0.7, N_rho = 10, theta_c = 0.6, theta_f = 0.8, k_release = 5, rho_prior = 0.8, belief = True, beta = 0.5, eps = 0.1, b_floor = 0.01.

### The decoder, participant by participant (held-out DB2, user-only)

```
participant  objects  first grasp correct  window accuracy  confidence   ECE  user-only utility
    DB2_S07       48                0.583            0.554       0.651 0.110              0.242
    DB2_S09       48                0.667            0.714       0.647 0.083              0.310
    DB2_S12       48                0.438            0.456       0.551 0.123              0.092
    DB2_S13       48                0.729            0.755       0.678 0.114              0.422
    DB2_S21       48                0.625            0.534       0.593 0.095              0.390
    DB2_S25       48                0.479            0.490       0.489 0.081              0.121
    DB2_S28       48                0.604            0.367       0.557 0.262              0.345
    DB2_S31       48                0.771            0.719       0.639 0.158              0.386
    DB2_S32       48                0.500            0.539       0.553 0.097              0.289
    DB2_S33       48                0.396            0.546       0.581 0.068              0.181
```

## 2. Every important number, how it is computed, and where to check it

### Sample and decoder

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| Held-out DB2 participants | **10** | count of participants in the main run | split.json; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| Objects per participant and configuration | **48** | 8 grasps x 6 repetitions found in the recordings | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column n_trials |
| DB3 participants | **11** | count of participants read | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, db = DB3 |
| DB6 participants | **10** | count of participants read | participant_summary_drift.csv |
| First grasp correct under user-only (%) | **58** | share of objects whose first closed grasp equals the recorded grasp, mean over participants | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, config L0, column first_correct |
| Mean confidence in active windows | **0.59** | mean top probability the policy saw, windows with activation at or above theta_a | main_windows.csv.gz -> column decoder_conf |
| Accuracy in active windows | **0.57** | share of those windows whose top grasp is the recorded grasp | main_windows.csv.gz -> column decoder_acc |
| Expected calibration error | **0.12** | 10-bin gap between confidence and accuracy, mean over participants | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column ece |

### Table V: utility by configuration (mean [95% CI])

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| L0 (user-only) | **0.28 [0.21, 0.34]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| L1 | **0.46 [0.38, 0.53]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| L2 | **0.41 [0.35, 0.48]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| L3 | **0.47 [0.42, 0.52]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| L4 | **0.47 [0.42, 0.53]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| Simple blend | **0.54 [0.48, 0.59]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| Autonomy-only | **−0.21 [−0.34, −0.10]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |
| Oracle | **0.79 [0.76, 0.81]** | mean over participants of the per-participant mean utility; CI = participant bootstrap, 10,000 resamples | table5_DB2.csv; participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility |

### Paired differences (same participants, same objects)

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| L1 minus user-only, utility | **+0.180** | per-participant difference, then mean; CI in ci_L1_L0 | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
|   95% CI | **[0.100, 0.255]** | participant bootstrap of the paired differences | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L2 minus user-only, utility | **+0.135** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
|   95% CI | **[0.097, 0.176]** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
|   effect size d_z | **1.99** | mean difference / SD of the differences | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L2 minus autonomy-only | **+0.624** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
|   95% CI | **[0.503, 0.766]** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L2 minus simple blend | **−0.124** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
|   95% CI | **[−0.189, −0.053]** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L3 minus user-only | **+0.191** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L3 minus L2 | **+0.056** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L4 minus L3 | **+0.004** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| L1 minus user-only, harm | **−0.242** | paired difference in mean harm per object | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column harm |
| L1 minus user-only, time (s) | **+0.60** | paired difference in mean completion time | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column time_s |
| L3 minus user-only, context right | **+0.377** | objects whose simulated cue was right | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility_ctx_right |
| L3 minus user-only, context wrong | **−0.704** | objects whose simulated cue was wrong | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column utility_ctx_wrong |
| L2 closed a grasp other than the user's (% of objects) | **11** | share of objects with a machine choice at selection | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column share_select |
| Mean ALI on L2's machine choices | **0.066** | ALI averaged over those objects only | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column ali_machine |
| Mean ALI on the blend's machine choices | **0.292** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| Severe harm, user-only (% of objects) | **11.9** | fragile object crushed or wrong grasp closed on it | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column severe |
| Severe harm, L1 (%) | **3.5** | as above | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |

### Transfer, drift, reliance

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| L2 minus user-only on DB3 | **+0.373** | paired difference, participants with amputation | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, db = DB3 |
|   95% CI | **[0.223, 0.540]** | participant bootstrap | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |
| Rank correlation of configuration means, DB3 vs DB2 | **0.98** | Spearman over the 8 configurations | table5_DB2.csv and table5_DB3.csv |
| Day 1 minus later days, L0 (DB6) | **−0.004** | per-participant mean utility on day 1 minus days 2-5 | participant_summary_drift.csv |
| Day 1 minus later days, L2 | **−0.050** | as above | participant_summary_drift.csv |
| Day 1 minus later days, L3 | **−0.023** | as above | participant_summary_drift.csv |
| DRG at L2 | **0.26** | P(follow | context right) - P(follow | context wrong), disagreement objects only | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz, column DRG |
|   95% CI | **[0.19, 0.33]** | participant bootstrap | participant_summary_main.csv (one row per participant and configuration), built from main_trials.csv.gz |

### Stress tests

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| Reliability at which L3 without R6 falls below user-only | **r = 0.5** | first r, moving down, whose 95% CI of the paired difference is wholly below 0 | stress_r_vs_user_only.csv |
| Same, L3 with R6 | **none in the tested range** | as above | stress_r_vs_user_only.csv |
| Same, L2 | **none in the tested range** | as above | stress_r_vs_user_only.csv |
| What R6 is worth at r <= 0.6 | **+0.134** | L3 minus L3-without-R6, paired, pooled over r <= 0.6 | participant_summary_sweep.csv |
|   95% CI | **[0.046, 0.240]** | participant bootstrap | participant_summary_sweep.csv |
| User-only utility without added noise | **0.278** | mean over participants | participant_summary_noise.csv |
| User-only utility at the largest noise | **0.004** | mean over participants | participant_summary_noise.csv |
| Sensitivity: sign of L2 minus user-only unchanged | **14 of 14** | count over the one-at-a-time variants | sensitivity.csv |
| Sensitivity: best level unchanged | **9 of 14** | count over the variants | sensitivity.csv |

### Belief across windows (Chapter 10) and its ablation

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| beta (evidence tempering) | **0.5** | chosen on development participants: lowest calibration error | params_frozen.json; run_log.txt, line 'tune belief' |
| eps (leak toward uniform) | **0.1** | chosen with beta | params_frozen.json |
| First grasp correct on single windows (%) | **58** | same run with the belief switched off | participant_summary_perwin.csv |
| Calibration error on single windows | **0.10** | as above | participant_summary_perwin.csv |
| Belief minus single windows, L0 utility | **+0.050** | paired by participant | participant_summary_main.csv and participant_summary_perwin.csv |
| Belief minus single windows, L1 utility | **+0.021** | paired by participant | same two files |
| Belief minus single windows, L2 utility | **+0.097** | paired by participant | same two files |

### Review items: calibration, checker on baselines, decoder quality, informative confidence

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| Median temperature (held-out DB2) | **1.54** | per-participant median of the fitted temperatures | main_trials.csv.gz, column temp |
| Calibration error, uncalibrated single windows | **0.16** | run with temperature scaling and belief off | participant_summary_raw.csv |
| Calibration error, temperature-scaled single windows | **0.10** | run with the belief off | participant_summary_perwin.csv |
| L1 minus user-only, uncalibrated | **+0.197** | paired by participant | participant_summary_raw.csv |
| L1 minus user-only, temperature-scaled | **+0.209** | paired by participant | participant_summary_perwin.csv |
| Rule violations, simple blend judged as L2 | **171** | the rule checker run on a baseline outside the scheme; violations are expected | rule_check_on_baselines.csv |
| Rule violations, autonomy-only judged as L4 | **1,398** | as above | rule_check_on_baselines.csv |
| Autonomy-only started before the user (% of objects) | **87** | share of objects with a false-closure charge | main_trials.csv.gz, column premature |
| Spearman correlation: (L2 minus blend) vs first-grasp accuracy | **+0.58** | one point per held-out participant | l2_minus_blend_vs_accuracy.csv; fig5_l2_minus_blend_vs_accuracy.png |
| L3 minus user-only with informative context confidence | **+0.212** | sensitivity run: confidence 0.70-0.95 when right, 0.55-0.80 when wrong | sens_trials.csv.gz, variant 'informative context confidence' |
|   same with uninformative confidence | **+0.191** | the frozen configuration | sens_trials.csv.gz, variant 'frozen' |
| Held-out DB2 subject numbers | **7, 9, 12, 13, 21, 25, 28, 31, 32, 33** | from the seeded split | split.json |

### Checks of the implementation

| Number | Value | How it is computed | Where to check |
| --- | --- | --- | --- |
| Rule violations (must be 0) | **0** | every logged window tested against R1-R9 | rule_violations.csv |
| Windows checked | **1,528,738** | sum over all runs | rule_violations.csv, column windows |
| Scenario checks passed | **65** | log equals the prediction written in advance | scenarios.csv |
| Scenario checks in total | **65** | 15 scenarios x the levels each applies to | scenarios.csv |
| Non-conforming policies caught | **3** | negative controls that failed, as they must | scenarios.csv, ids NC1-NC3 |

### The six registered hypotheses

| | Test | p | Holm threshold | Result |
| --- | --- | --- | --- | --- |
| H1 | L2 > user-only and L2 > autonomy-only (utility, r = 0.8) | 0.0010 | 0.0100 | supported |
| H2 | with R6 disabled: L3 > L2 at r >= 0.9 and L3 < L2 at r <= 0.6 | 0.0068 | 0.0250 | supported |
| H3 | L1 harm < L0 and L1 time > L0 | 0.0020 | 0.0167 | supported |
| H4 | Spearman(DB2 configuration means, DB3 means) > 0 | 0.0000 | 0.0083 | supported |
| H5 | utility drop day 1 -> later days: L0 > L2 and L0 > L3 | 0.3125 | 0.0500 | not supported |
| H6 | DRG at L2 > 0 (r = 0.8) | 0.0010 | 0.0125 | supported |

Source: hypotheses.csv. Wilcoxon signed-rank on the per-participant values.

## 3. Independent recomputation

These lines recompute headline numbers a second way: straight from the object-level log (main_trials.csv.gz), mean per participant, then mean over participants. They do not use the code that writes the paper's numbers.

| Number | Recomputed from the log | In paper_numbers.json | |
| --- | --- | --- | --- |
| Mean utility, L0 | +0.278 | 0.28 [0.21, 0.34] | agrees |
| Mean utility, L1 | +0.458 | 0.46 [0.38, 0.53] | agrees |
| Mean utility, L2 | +0.413 | 0.41 [0.35, 0.48] | agrees |
| Mean utility, L3 | +0.469 | 0.47 [0.42, 0.52] | agrees |
| Mean utility, L4 | +0.473 | 0.47 [0.42, 0.53] | agrees |
| Mean utility, Blend | +0.537 | 0.54 [0.48, 0.59] | agrees |
| Mean utility, Auto | -0.211 | −0.21 [−0.34, −0.10] | agrees |
| Mean utility, Oracle | +0.789 | 0.79 [0.76, 0.81] | agrees |
| L1 minus L0 | +0.180 | +0.180 | agrees |
| L2 minus L0 | +0.135 | +0.135 | agrees |
| L2 minus Auto | +0.624 | +0.624 | agrees |
| L2 minus Blend | -0.124 | −0.124 | agrees |

**Result: every recomputed number agrees.**

To do the same by hand:

```python
import pandas as pd
t = pd.read_csv('results/main_trials.csv.gz')
t = t[(t.db == 'DB2') & (t.r == 0.8)]
by = t.groupby(['config', 'participant']).utility.mean().unstack(0)
print(by.mean())                                   # Table V, utility column
print((by['L1 Guarded'] - by['User-only (L0)']).mean())   # L1 minus user-only
```

## 4. What the run printed (run_log.txt)

```
[09:06:10] [main]
[09:06:14]   main DB2: 10 participants x 8 configurations
[09:06:19]   main DB3: 11 participants x 8 configurations
[09:06:19] [perwin]
[09:06:22]   single-window ablation DB2: 10 participants x 8 configurations
[09:06:22] [raw]
[09:06:25]   uncalibrated single-window ablation DB2: 10 participants
[09:06:25] [sweep]
[09:06:29]   sweep r=0.5
[09:06:33]   sweep r=0.6
[09:06:37]   sweep r=0.7
[09:06:41]   sweep r=0.8
[09:06:45]   sweep r=0.9
[09:06:49]   sweep r=0.95
[09:06:49] [noise]
[09:06:52]   decoder noise sd=0.0
[09:06:56]   decoder noise sd=0.5
[09:07:00]   decoder noise sd=1.0
[09:07:04]   decoder noise sd=1.5
[09:07:04] [drift]
[09:07:18]   drift DB6 day1: 10 participants (decoder trained on day1)
[09:07:30]   drift DB6 day2: 10 participants (decoder trained on day1)
[09:07:44]   drift DB6 day3: 10 participants (decoder trained on day1)
[09:07:57]   drift DB6 day4: 10 participants (decoder trained on day1)
[09:08:13]   drift DB6 day5: 10 participants (decoder trained on day1)
[09:08:13] [sens]
[09:08:14]   sensitivity: frozen
[09:08:15]   sensitivity: harm x0.5
[09:08:17]   sensitivity: harm x2
[09:08:19]   sensitivity: c_w x0.5
[09:08:20]   sensitivity: c_w x2
[09:08:22]   sensitivity: tau=0.05
[09:08:23]   sensitivity: tau=0.15
[09:08:25]   sensitivity: tau=0.20
[09:08:27]   sensitivity: theta_o=0.50
[09:08:28]   sensitivity: theta_o=0.70
[09:08:30]   sensitivity: rho_min=0.60
[09:08:31]   sensitivity: rho_min=0.80
[09:08:33]   sensitivity: theta_c=0.50
[09:08:34]   sensitivity: theta_c=0.70
[09:08:36]   sensitivity: informative context confidence
[09:08:36] [analyze]
[09:12:01]   rule violations (must be 0): 0 in 1528738 windows
[09:12:01] hypothesis        p  supported
[09:12:01]         H1 0.000977       True
[09:12:01]         H2 0.006836       True
[09:12:01]         H3 0.001953       True
[09:12:01]         H4 0.000017       True
[09:12:01]         H5 0.312500      False
[09:12:01]         H6 0.000977       True
[09:12:01] ==============================================================================
[09:12:01] IMPORTANT NUMBERS OF THIS RUN (full list with sources: RUN_REPORT.md)
[09:12:01] ==============================================================================
[09:12:01] Participants: 10 held-out DB2, 11 DB3, 10 DB6; 48 objects each per configuration
[09:12:01] Decoder: first grasp correct 58%; confidence 0.59 vs accuracy 0.57; ECE 0.12
[09:12:01] Belief: beta 0.5, eps 0.1
[09:12:01] Utility per object, mean [95% CI]:
[09:12:01]   L0 user-only    0.28 [0.21, 0.34]
[09:12:01]   L1              0.46 [0.38, 0.53]
[09:12:01]   L2              0.41 [0.35, 0.48]
[09:12:01]   L3              0.47 [0.42, 0.52]
[09:12:01]   L4              0.47 [0.42, 0.53]
[09:12:01]   Simple blend    0.54 [0.48, 0.59]
[09:12:01]   Autonomy-only   −0.21 [−0.34, −0.10]
[09:12:01]   Oracle          0.79 [0.76, 0.81]
[09:12:01] L1 - user-only: +0.180 [0.100, 0.255]    L2 - user-only: +0.135 [0.097, 0.176]
[09:12:01] L2 - autonomy-only: +0.624 [0.503, 0.766]    L2 - blend: −0.124 [−0.189, −0.053]
[09:12:01] L3 - user-only, context right / wrong: +0.377 / −0.704    R6 worth: +0.134 [0.046, 0.240]
[09:12:01] Hypotheses: H1 supported (p < 0.001); H2 supported (p = 0.007); H3 supported (p = 0.002); H4 supported (p < 0.001); H5 not supported (p = 0.312); H6 supported (p < 0.001)
[09:12:01] Rule violations: 0 in 1,528,738 windows    Scenario checks: 65/65    Negative controls caught: 3/3
[09:12:01] ==============================================================================
[09:12:01] Independent recomputation from the object-level log: every number agrees
[09:12:01] Full list of numbers, how each is computed and where to check it: C:\Users\shobh\psa_levels_code\psa_levels\results\RUN_REPORT.md
[09:12:01] done in 350 s -> C:\Users\shobh\psa_levels_code\psa_levels\results/

===== run started 2026-12-04 09:27:14: run_all.py --adapter ninapro --data C:\Users\shobh\psa_levels_code\psa_levels\ninapro --out C:\Users\shobh\psa_levels_code\psa_levels\results =====
[09:27:14] [scen] 65/65 scenario checks passed; negative controls failed as required: 3/3
[09:27:14] [tune] skipped: C:\Users\shobh\psa_levels_code\psa_levels\results\params_frozen.json exists (parameters stay frozen; --refreeze overrides)
[09:27:14] [main]
[09:27:18]   main DB2: 10 participants x 8 configurations
[09:27:22]   main DB3: 11 participants x 8 configurations
[09:27:22] [perwin]
[09:27:25]   single-window ablation DB2: 10 participants x 8 configurations
[09:27:25] [raw]
[09:27:28]   uncalibrated single-window ablation DB2: 10 participants
[09:27:28] [sweep]
[09:27:33]   sweep r=0.5
[09:27:37]   sweep r=0.6
[09:27:41]   sweep r=0.7
[09:27:45]   sweep r=0.8
[09:27:49]   sweep r=0.9
[09:27:53]   sweep r=0.95
[09:27:53] [noise]
[09:27:56]   decoder noise sd=0.0
[09:28:00]   decoder noise sd=0.5
[09:28:04]   decoder noise sd=1.0
[09:28:08]   decoder noise sd=1.5
[09:28:08] [drift]
[09:28:22]   drift DB6 day1: 10 participants (decoder trained on day1)
[09:28:34]   drift DB6 day2: 10 participants (decoder trained on day1)
[09:28:47]   drift DB6 day3: 10 participants (decoder trained on day1)
[09:29:00]   drift DB6 day4: 10 participants (decoder trained on day1)
[09:29:14]   drift DB6 day5: 10 participants (decoder trained on day1)
[09:29:14] [sens]
[09:29:16]   sensitivity: frozen
[09:29:17]   sensitivity: harm x0.5
[09:29:19]   sensitivity: harm x2
[09:29:20]   sensitivity: c_w x0.5
[09:29:22]   sensitivity: c_w x2
[09:29:23]   sensitivity: tau=0.05
[09:29:25]   sensitivity: tau=0.15
[09:29:26]   sensitivity: tau=0.20
[09:29:28]   sensitivity: theta_o=0.50
[09:29:29]   sensitivity: theta_o=0.70
[09:29:31]   sensitivity: rho_min=0.60
[09:29:32]   sensitivity: rho_min=0.80
[09:29:34]   sensitivity: theta_c=0.50
[09:29:35]   sensitivity: theta_c=0.70
[09:29:37]   sensitivity: informative context confidence
[09:29:37] [analyze]
```
