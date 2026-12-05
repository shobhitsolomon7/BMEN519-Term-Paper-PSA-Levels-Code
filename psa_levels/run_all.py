#!/usr/bin/env python3
"""One command regenerates every table, figure and number in the paper (Section IV-E).

    python run_all.py --adapter ninapro --data PATH/TO/ninapro   # REAL Ninapro EMG (DB2, DB3, DB6) -> results/
    python run_all.py --adapter mock                             # toy decoder, FAKE numbers -> results_mock/
    python run_all.py --adapter harness                          # the course harness, once adapter.py is filled in
    python run_all.py --steps analyze --out results              # rebuild tables and figures from the logs alone

Steps (each can be run alone with --steps a,b,c):
    scen    second validation leg: 15 activity scenarios with predicted behaviour, 3 negative controls
    tune    choose theta_a on the 30 DB2 development participants; write params_frozen.json (skipped if frozen)
    main    L0-L4 + simple blend + autonomy-only + oracle at r = 0.8 on the 10 held-out DB2 and all DB3 participants
    sweep   stress test 1: the same configurations on held-out DB2 for r = 0.5 ... 0.95
    noise   stress test 2: injected decoder error, feature-noise SD 0, 0.5, 1.0, 1.5
    drift   stress test 3: DB6, decoder trained on day 1, tested on days 1-5
    sens    sensitivity: one-at-a-time changes to harm values, waiting cost, tau, theta_o, rho_min, theta_c
    analyze rule checks, participant summaries, H1-H6 with Holm, Table V, Figs. 3-4, results_text.md,
            paper_numbers.json (then run fill_paper.py to put the numbers into the paper)
"""
import argparse
import json
import os
import sys
import time

from psa.adapter import get_adapter
from psa.analysis import analyze
from psa.interface import Params
from psa.runner import (freeze, load_frozen, run_drift, run_main, run_noise, run_perwin, run_raw, run_sens, run_sweep, save_qc,
                        split_db2, tune)

SEED = 519
R_MAIN = 0.8
R_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
NOISE = [0.0, 0.5, 1.0, 1.5]


ANALYSIS_VERSION = "2026-11-28"      # temperature scaling, belief across windows, false-closure charge


class _Tee:
    """Everything the run prints also goes to results/run_log.txt, each line with the time it was printed."""

    def __init__(self, stream, path, cmd):
        self.stream, self.f, self.bol = stream, open(path, "a", encoding="utf-8"), True
        self.f.write(f"\n===== run started {time.strftime('%Y-%m-%d %H:%M:%S')}: {cmd} =====\n")

    def write(self, s):
        for part in s.splitlines(True):                 # the file first: it is UTF-8 and cannot refuse a character
            if self.bol:
                self.f.write(time.strftime("[%H:%M:%S] "))
            self.f.write(part)
            self.bol = part.endswith("\n")
        self.f.flush()
        try:
            self.stream.write(s)
        except UnicodeEncodeError:                      # a Windows console that cannot show a minus sign or >=
            enc = getattr(self.stream, "encoding", None) or "ascii"
            self.stream.write(s.encode(enc, "replace").decode(enc))

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="mock", choices=["mock", "ninapro", "harness"])
    ap.add_argument("--data", default=None, help="Ninapro root folder (contains DB2/, DB3/, DB6/)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", default="scen,tune,main,perwin,raw,sweep,noise,drift,sens,analyze")
    ap.add_argument("--refreeze", action="store_true",
                    help="re-tune and overwrite params_frozen.json (only before looking at held-out results)")
    args = ap.parse_args()
    out = args.out or ("results_mock" if args.adapter == "mock" else "results")
    os.makedirs(out, exist_ok=True)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = set(steps) - {"scen", "tune", "main", "perwin", "raw", "sweep", "noise", "drift", "sens", "analyze"}
    if unknown:
        raise SystemExit(f"unknown step(s): {', '.join(sorted(unknown))}")
    frozen = os.path.join(out, "params_frozen.json")
    t0 = time.time()
    for st in (sys.stdout, sys.stderr):                 # never let a console code page stop the run
        try:
            st.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    sys.stdout = _Tee(sys.stdout, os.path.join(out, "run_log.txt"), " ".join(sys.argv))

    if "scen" in steps:
        from psa.scenarios import run_all as run_scenarios
        sc = run_scenarios()
        sc.to_csv(os.path.join(out, "scenarios.csv"), index=False)
        import hashlib
        pred = sc[["id", "policy", "predicted"]].to_csv(index=False).encode("utf-8")
        with open(os.path.join(out, "scenario_predictions.sha256.txt"), "w") as f:
            f.write(hashlib.sha256(pred).hexdigest() + "  predictions of scenarios.csv (columns id, policy, "
                    "predicted)\n")
        n, nc = sc[~sc.id.str.startswith("NC")], sc[sc.id.str.startswith("NC")]
        print(f"[scen] {int(n.passed.sum())}/{len(n)} scenario checks passed; "
              f"negative controls failed as required: {int((~nc.passed).sum())}/{len(nc)}")
    if steps == ["scen"]:
        return

    if not set(steps) & {"tune", "main", "perwin", "raw", "sweep", "noise", "drift", "sens"}:
        # analysis only: every table, figure and number is rebuilt from the logs in `out`; no recordings are read
        if not os.path.exists(frozen):
            raise SystemExit(f"{frozen} not found: `--steps analyze` needs the logs of an earlier full run in {out}/")
        with open(frozen) as f:
            mock = json.load(f).get("adapter") == "mock"
        if mock:
            print("*** MOCK DECODER: every number below is FAKE and must not be reported. ***")
        print(f"[analyze] from the logs in {out}/")
        analyze(out, load_frozen(frozen), R_MAIN, mock=mock)
        print(f"done in {time.time() - t0:.0f} s -> {out}/")
        return

    ad = get_adapter(args.adapter, args.data)
    mock = args.adapter == "mock"
    if mock:
        print("*** MOCK DECODER: every number below is FAKE and must not be reported. ***")
    dev_pids, test_pids = split_db2(ad, SEED)
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump(dict(seed=SEED, development=dev_pids, held_out=test_pids), f, indent=2)
    if "tune" in steps:
        old = False
        if os.path.exists(frozen):
            with open(frozen) as f:
                fz = json.load(f)
                old = "beta" not in fz.get("params", {}) or fz.get("analysis_version") != ANALYSIS_VERSION
        if old:
            print(f"[tune] {frozen} is from an earlier version of the analysis: tuning again on the development "
                  f"participants")
        if os.path.exists(frozen) and not args.refreeze and not old:
            print(f"[tune] skipped: {frozen} exists (parameters stay frozen; --refreeze overrides)")
        else:
            print("[tune] theta_a, then the belief parameters (beta, eps), on development participants only")
            p = tune(ad, dev_pids, R_MAIN, SEED)
            freeze(p, frozen, dict(seed=SEED, r=R_MAIN, development_participants=dev_pids, adapter=ad.name,
                                   analysis_version=ANALYSIS_VERSION))
            print(f"  frozen -> {frozen}")
    if not os.path.exists(frozen):
        freeze(Params(), frozen, dict(seed=SEED, r=R_MAIN, development_participants=dev_pids, adapter=ad.name,
                                      note="defaults, not tuned (the tune step was not run)"))
    params = load_frozen(frozen)

    if "main" in steps:
        print("[main]"); run_main(ad, params, test_pids, R_MAIN, SEED, out)
    if "perwin" in steps:
        print("[perwin]"); run_perwin(ad, params, test_pids, R_MAIN, SEED, out)
    if "raw" in steps:
        print("[raw]"); run_raw(ad, params, test_pids, R_MAIN, SEED, out)
    if "sweep" in steps:
        print("[sweep]"); run_sweep(ad, params, test_pids, R_SWEEP, SEED, out)
    if "noise" in steps:
        print("[noise]"); run_noise(ad, params, test_pids, NOISE, R_MAIN, SEED, out)
    if "drift" in steps:
        print("[drift]"); run_drift(ad, params, R_MAIN, SEED, out)
    if "sens" in steps:
        print("[sens]"); run_sens(ad, params, test_pids, R_MAIN, SEED, out)
    save_qc(ad, out)
    if "analyze" in steps:
        print("[analyze]"); analyze(out, params, R_MAIN, mock=mock)
    print(f"done in {time.time() - t0:.0f} s -> {out}/")


if __name__ == "__main__":
    main()
