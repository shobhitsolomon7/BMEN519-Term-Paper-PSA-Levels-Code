# Levels of shared autonomy for a myoelectric hand: code

Code for the paper "Levels of Shared Autonomy for Upper-Limb Prostheses: A User-Initiated Five-Level Scheme
with Log-Checkable Rules" (BMEN 519 term project, Team 9: Savaira Mann, Shobhit Solomon).

## Quick start

```
pip install -r requirements.txt
python -m pytest                 # 48 unit tests, no data needed
python run_all.py --steps scen   # scenario leg: 65 of 65 checks, 3 negative controls (no data needed)
python run_everything.py         # full analysis; downloads Ninapro DB2, DB3 and DB6 under your own registration
```

- `psa/` holds the level policies (L0 to L4), the rule checker (R1 to R9), the Ninapro loader and decoder, the
  task simulation, the metrics and the statistics.
- `results/paper_numbers.json` holds every number reported in the paper, as written by the code.
- `scenarios.csv` and `scenarios.md` hold the 15 activity scenarios with their predicted behaviour.
- The Ninapro recordings are not included. They are public at https://ninapro.hevs.ch and are downloaded under
  each user's own registration.

The rest of this file is the working guide written for the team during the project.

---

## Project notes

BMEN 519 term project, Team 9 (Savaira Mann, Shobhit Solomon). This folder implements the paper's levels
L0–L4, the nine interaction rules, the rule checker, the task simulation, every metric, the registered
hypotheses H1–H6, Table V, Figs. 3–4 and the script that writes the numbers into the paper.

**What is already real.** The scenario leg (Section V-A, Table IV): 65 of 65 checks pass and the 3 negative
controls fail, and it needs no data. **What needs you.** Every other number in Section V comes from Ninapro
recordings that each team member has to download under their own registration.

## What changed on November 24 (Chapter 10 update)

The analysis now follows the course's Chapter 10 (shared autonomy):

- **Goal belief across windows** (`psa/belief.py`). The policies no longer act on one EMG window. Every window updates
  a belief over the eight grasps with Bayes' rule (Eqs. 10.2-10.3). The belief starts uniform for each object.
- **Belief inertia remedies.** A leak toward uniform (`eps`, the user may change their mind) and a floor (0.01).
- **Tempered evidence** (`beta`). Neighbouring windows are not independent, so the evidence is raised to a power
  of at most 1. It plays the part of the rationality coefficient of the Boltzmann user model.
- **Rest is not evidence.** A window below the activation threshold does not update the belief.
- **Tuning.** `beta` and `eps` are chosen on the 30 development participants only, by the lowest calibration error
  under user-only control. No level or baseline utility enters the choice. An old `params_frozen.json` (without
  these two values) is detected and tuned again automatically.
- **Ablation** (step `perwin`). The held-out DB2 comparison is run again with the belief off, so the paper can say
  what the belief changed.
- **Unit tests.** 48 tests; one reproduces Example 10.3 of the chapter (0.776, 0.207, 0.018).

Every number in the paper changes, so run everything again (the decoded recordings are cached, so it is faster than
the first run). Put `Levels of Shared Autonomy for Upper-Limb Prostheses_Team9_TEMPLATE.docx` in this folder first:
`run_everything.py` fills it and writes `Team9_Paper_Final_updated.docx`. It also writes
`results/presentation_numbers.md`, the numbers each slide must show.

The sentences of the abstract, Section V-D, the Discussion and the Conclusion whose wording depends on the outcome
are written by `psa/report.py` (`narrative`). The run ends with a CHECK BEFORE SUBMITTING list: read it.

## What changed on November 28 (Dr. Park's comments on the interim report, and the run error)

- **Run error fixed.** The last run stopped at the very end because a Windows console could not print a minus
  sign. `run_everything.py` now shows the output of every step inside the notebook, forces UTF-8, and saves the
  last lines of a failed step in `last_error.txt`.
- **Temperature scaling** of the LDA output, fitted on a held-out training repetition; calibration error is
  reported before and after, and L1 is run both ways (steps `raw` and `perwin`).
- **False-closure charge.** A grasp started with no user activation costs H_g. Only autonomy-only can incur it.
  The oracle now waits for the user's activation.
- **Informative context confidence**: one extra sensitivity run (higher confidence when the context is right).
- **The rule checker is run on the baselines** (blend judged as L2, autonomy-only judged as L4), where it should
  and does report violations: `results/rule_check_on_baselines.csv`.
- **L2 minus blend against decoder accuracy**, per participant: `results/l2_minus_blend_vs_accuracy.csv` and
  `fig5_l2_minus_blend_vs_accuracy.png`.
- **Scenario predictions hash**: `results/scenario_predictions.sha256.txt`.
- The decoding cache is rebuilt once (the temperature is new), so this run takes as long as the first one.

**What to send Dr. Park** (he received no code): this folder zipped, with `results/` inside it:
`params_frozen.json`, the `*_windows.csv.gz` and `*_trials.csv.gz` logs, `scenarios.csv`, `RUN_REPORT.md`, `README.md`.
Send the zip itself or a link he can open; a `localhost` link only works on your own computer.

## Where to see every number and how it was made

At the end of a run the console prints the important numbers, and three files are written to `results/`:

- `RUN_REPORT.md`: the process step by step with the counts of this run, the decoder participant by participant,
  every important number with how it is computed and which file to check it in, the six hypothesis tests, and an
  independent recomputation of the headline numbers straight from the object-level log (it must say "every
  recomputed number agrees").
- `run_log.txt`: everything the run printed, with the time of each line (including the score of every tuning
  candidate).
- `presentation_numbers.md`: the numbers each slide must show.

## 0. The short way

Double-click `RUN_ME.bat` (Windows), or type `python run_everything.py` in this folder, or run
`%run run_everything.py` in a Jupyter notebook saved in this folder. It installs missing packages, checks
the code, downloads DB2 and DB3, runs the analysis and fills the paper (`Team9_filled.docx`). Run it again
if it stops: it continues where it left off. The sections below describe the same steps one by one.

**Finishing the final paper.** `Team9_Paper_Final.docx` (the submitted interim paper) is in this folder. Run
`python run_everything.py --db DB2 DB3 DB6` to add the five-day DB6 recordings: nothing already downloaded or
decoded is repeated, H5 is tested, and `Team9_Paper_Final_updated.docx` is written with the DB6 sentences
updated. Figs. 3 and 4 do not change, because they use DB2 and DB3 only.

## 1. Quick start

```bash
pip install numpy scipy pandas matplotlib pytest
python -m pytest -q                                       # 48 unit tests, a few seconds
python -m psa.scenarios                                   # the scenario leg (no data needed)
python download_ninapro.py --data ninapro                 # fetch the recordings           (see section 2)
python run_all.py --adapter ninapro --data ninapro        # REAL results -> results/
python fill_paper.py BMEN519_Team9_Paper_Draft9.docx results -o BMEN519_Team9_Paper_filled.docx
```

Short of time? `python download_ninapro.py --data ninapro --db DB2 DB3` skips the five-day DB6 recordings
(the largest download). The run then covers every comparison and stress test except the day-to-day shift,
and the filled paper says that H5 has not been tested yet. Add DB6 later and run the same commands again.

Python 3.10 or newer. Nothing else is required. `fill_paper.py` uses the standard library only.

To try the pipeline before you have data: `python run_all.py --adapter mock` writes `results_mock/`. Those
numbers come from a toy decoder and are **fake**; the figures are stamped "MOCK DATA" and `fill_paper.py`
refuses them.

To rebuild every table, figure and number from saved logs, without the recordings (this is what a reader of
the submission can run): `python run_all.py --steps analyze --out results`.

## 2. Getting the Ninapro data

1. Each team member registers at <https://ninapro.hevs.ch> and accepts the terms.
2. Run `python download_ninapro.py --data ninapro`. It fetches each subject zip from the links on the
   Ninapro pages, keeps only the files this project reads and deletes the zip, so a second run continues
   where the first stopped. It was written without access to the server and is therefore untested against
   it: if a download is refused, it lists the files to fetch in your browser, and
   `--zips FOLDER` then uses those. Doing it all by hand works too:
   download every subject zip from the DB2, DB3 and DB6 pages and unzip them into three folders named
   exactly `DB2`, `DB3` and `DB6` inside one data folder (DB2 and DB3 use the same file names, so they must
   not be mixed): `ninapro/DB2/.../S1_E2_A1.mat`, `ninapro/DB3/.../S1_E2_A1.mat`,
   `ninapro/DB6/.../S1_D1_T1.mat`. Sub-folder names below that do not matter; files are found recursively.
   For DB2 and DB3 only the Exercise 2 file of each subject is read (`_E2_`: the 23 grasping and functional
   movements, Exercise C in the dataset paper). Expect 40 files for DB2, 11 for DB3 and 100 for DB6
   (10 subjects x 5 days x 2 sessions).
3. **Check the grasp list before the first run.** `E2_GRASPS = [1, 3, 5, 10, 13, 15, 17, 18]` in
   `psa/ninapro.py` are positions within Exercise 2 (the 23 grasping and functional movements). They are
   meant to be: large diameter, fixed hook, medium wrap, power sphere, tripod, tip pinch, lateral, parallel
   extension. Compare with the movement figure in the DB2 dataset paper (Atzori et al., 2014) and edit the
   list if the order differs. The paper names these eight grasps, so the list and the paper must agree.
4. Run `python run_all.py --adapter ninapro --data PATH/TO/ninapro`. The first run reads and decodes every
   recording; most of the time goes into opening the .mat files, so expect tens of minutes on a laptop (8 GB
   of RAM is enough because only two recordings are held at a time). Decoder outputs are cached in
   `ninapro/_psa_cache/`, so later runs take minutes. If a file is in the newer MATLAB v7.3 format the loader
   asks for `pip install h5py`.
5. Read `results/results_text.md` and `results/qc.csv`. `rule_violations.csv` must contain only zeros. If
   `results_text.md` shows a "CHECK THE PAPER" line, do what it says.
6. Write the download date into the paper (Section IV-A, highlighted).
7. For the submission, put the `results/` folder (about 100 MB of logs) into the code zip: the interim brief
   asks for the logs behind every reported number. Leave the Ninapro recordings and `_psa_cache/` out: they
   are large, and every user obtains the data under their own Ninapro registration.

## 3. What `run_all.py` does

| Step | What it runs | Paper |
|---|---|---|
| `scen` | 15 activity scenarios with predictions written in advance; 3 negative controls | IV-F, V-A, Table IV |
| `tune` | chooses θ_a ∈ {0.10, 0.20, 0.30} for user-only on the 30 DB2 development participants, then writes `params_frozen.json`. Skipped if that file exists | IV-E |
| `main` | L0–L4, simple blend, autonomy-only, oracle at r = 0.8 on the 10 held-out DB2 and all DB3 participants | V-C, Table V, Fig. 3 |
| `sweep` | the same on held-out DB2 for r = 0.5 … 0.95, plus L3 with R6 disabled | V-D, Fig. 4a, H2 |
| `noise` | feature-noise SD 0, 0.5, 1.0, 1.5 on held-out DB2 | V-D, Fig. 4b |
| `drift` | DB6: decoder trained on day 1, tested on every day | V-D, H5 |
| `sens` | 13 one-at-a-time changes to harm, c_w, τ, θ_o, ρ_min, θ_c | V-D |
| `analyze` | rule checks, participant summaries, H1–H6 with Holm, tables, figures, `results_text.md`, `paper_numbers.json` | V |

Run single steps with `--steps`, for example `--steps analyze`. The split (seed 519) is written to
`split.json`. **Do not delete `params_frozen.json` after you have looked at held-out results**; `--refreeze`
exists only for the case where you changed the grasp list before looking.

Outputs in `results/`: `results_text.md` (every number, readable), `paper_numbers.json` (the same numbers
keyed for the paper), `table5_DB2.csv`, `table5_DB3.csv`, `fig3_levels_vs_baselines.png`,
`fig4_stress_tests.png`, `hypotheses.csv`, `stress_*_vs_user_only.csv`, `sensitivity.csv`, `qc.csv`,
`rule_violations.csv` (**every count must be 0**; a non-zero count is a bug, not a finding),
`participant_summary_*.csv`, and the window and trial logs (`*_windows.csv.gz`, `*_trials.csv.gz`) behind
every number.

## 4. Putting the numbers into the paper

In the draft, every result is a yellow `[–]` and Figs. 3 and 4 are grey placeholders. Each `[–]` sits
inside a Word bookmark that names its value, which is how the script knows what goes where.

```bash
python fill_paper.py BMEN519_Team9_Paper_Draft9.docx results -o BMEN519_Team9_Paper_filled.docx
```

replaces each placeholder by its value in `results/paper_numbers.json`, removes its highlight, swaps in the
two figures and deletes the draft note in Section V. Use the paper file as delivered, or a copy saved from
Word: Google Docs removes the bookmarks. The filled file can be filled again after a new run. It then lists what it filled, anything it could not fill,
and the yellow text that only you can write (download date, names in the plan, the AI-use statement, the
instructor's comments), and prints a "CHECK BEFORE SUBMITTING" line for anything the fixed text of the
paper does not match, such as a partial download.

After filling: open the file in Word, check that the equations show, and check that Section VII ends on
page 8 (the limit is 8 pages before the references). Read Section V once against `results_text.md`: the
sentences are written to be true whichever way a result falls, but you are the ones defending them.

## 5. What is real and what is simulated

Real, from the recordings: the decoder's posterior over grasps in every 200 ms window (four time-domain
features per channel, shrinkage LDA, trained on other repetitions of the same participant), the activation
level (EMG amplitude above each channel's resting level, summed over channels and scaled by its 90th
percentile over the training movements, so rest is about 0), and the true grasp. Simulated, in
`psa/task.py`, from a seed that is identical for every configuration: the object (fragile or not, required
force, harm values), the context cue with reliability r, and the user's force, release and level commands.
The paper says the same in Section IV-B.

## 6. Files

| File | Paper | What it does |
|---|---|---|
| `psa/interface.py` | III, Table III | `Observation`, `Decision` (with U/A/B tags), `Params` |
| `psa/policies.py` | III-B, III-C, IV-C | `LevelPolicy(level)` for L0–L4, with rules R1 and R3–R9 built in |
| `psa/baselines.py` | IV-D | user-only (= L0), simple blend, autonomy-only, oracle |
| `psa/task.py` | IV-B | simulated object, context cue, synthetic user, closed-loop trial, utility |
| `psa/ninapro.py` | IV-A, IV-B | loads Ninapro files, quality checks, features, LDA, replay |
| `psa/scenarios.py` | IV-F, V-A | 15 activity scenarios, predictions, 3 negative controls |
| `psa/rules.py` | Table II | counts each rule's violation signature from the logs alone |
| `psa/metrics.py` | IV-D | utility split by context, severe harm, ALI, reliance (γ, OR, UR, DRG), calibration |
| `psa/stats.py` | IV-E | participant bootstrap CI, Wilcoxon, Holm, Cohen's d_z, Cohen's κ |
| `psa/runner.py` | IV-E | split, tuning, freezing, main run, stress tests, sensitivity |
| `psa/analysis.py`, `psa/report.py`, `psa/style.py` | V | hypotheses, tables, figures, result files |
| `psa/mock_harness.py` | — | toy decoder for testing. Fake numbers |
| `psa/adapter.py` | — | adapter contract, and a template for the course harness |
| `run_all.py`, `fill_paper.py` | IV-E | one command for the results, one for the paper |
| `download_ninapro.py` | IV-A | fetches the Ninapro zips and keeps only the files that are read |
| `scenarios.csv` | Table IV | the logged outcome of every scenario check reported in the paper |
| `kappa.py`, `classification_coding.csv` | VI (plan) | coding sheet and Cohen's κ for classifying published systems |

## 7. Design decisions the paper relies on

- **User-only is L0 and is not handicapped.** It acts on the decoder's top grasp in the first window the R1
  gate is open; θ_a, the only tuned parameter, is chosen to maximise its utility.
- **Simple blend = L2 without the feasible set.** It uses the published confidence-weighted rule
  (α = c_c / (c_c + c_u)) and keeps L2's override, pre-shape, force and release handling, so L2 against the
  blend isolates the agency budget.
- **The hold rule (R4) applies at L1 only**, the force floor (R5) at L1 and above, and neither at L0.
- **R3 needs an active user.** The synthetic user relaxes once the hand holds the intended grasp at the
  required force, so the replayed EMG cannot "override" a correct machine choice. A human study has to
  check that real users behave this way (Section VI).
- **R6 drops L3/L4 to L2**; ρ̂ counts objects not yet seen at the prior 0.8 and counts an object that was
  closed on but never released as a miss. `L3 without R6` (reliability sweep only) is the ablation behind H2.
- **Harm is charged once per object** for a wrong grasp and once for a crush. Success needs a release after
  three consecutive windows of correct grasp and force.
- **The oracle starts at the first window**, so it bounds every configuration, including autonomy-only.
  Autonomy-only also starts before the user's EMG, which the replay does not penalise (Section VI).
- **Multi-part hypotheses** carry their largest part p-value into the Holm correction.

## 8. Course harness (if it is released)

`psa/adapter.py` contains `CourseHarnessAdapter`, a template that maps the harness's per-window objects to
`Observation` and applies each `Decision` back. Fill in the TODOs, run the harness's own test suite on the
wrapper, then `python run_all.py --adapter harness --out results_v11` and compare with `results/`.
