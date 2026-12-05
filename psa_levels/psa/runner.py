"""Experiment runner (paper Section IV-E): split, tuning, freezing, main run, stress tests, sensitivity.

All window and trial logs are written to disk, so every metric can be recomputed later from the logs alone.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from .adapter import HarnessAdapter
from .baselines import make_baseline
from .interface import Params
from .policies import LevelPolicy

LEVEL_NAMES = {0: "User-only (L0)", 1: "L1 Guarded", 2: "L2 Bounded selection",
               3: "L3 Supervised", 4: "L4 Conditional"}
BASELINES = ["Simple blend", "Autonomy-only", "Oracle"]
ABLATION = "L3 without R6"          # L3 with the reliability fallback disabled (reliability sweep only)


def config_names():
    return [LEVEL_NAMES[l] for l in range(5)] + BASELINES


def factory(config: str, params: Params):
    for l, n in LEVEL_NAMES.items():
        if n == config:
            return lambda: LevelPolicy(l, params)
    if config == ABLATION:                          # rho_hat is never below 0, so R6 never fires
        return lambda: LevelPolicy(3, replace(params, rho_min=0.0))
    return lambda: make_baseline(config, params)


def split_db2(adapter: HarnessAdapter, seed: int, n_dev: int = 30):
    """Fixed, seeded split of DB2 into development (tuning) and held-out participants."""
    pids = list(adapter.participants("DB2"))
    if len(pids) < 40:                              # partial download: keep a 3:1 split
        n_dev = max(1, int(0.75 * len(pids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    return sorted(pids[:n_dev]), sorted(pids[n_dev:])


def run_condition(adapter, config, params, db, pids, session, r, seed, train_session=None, **labels):
    """One configuration on a list of participants. The seed depends on the participant only, so every
    configuration, reliability value and noise level sees the same objects in the same order."""
    W, T = [], []
    for pid in pids:
        pol = factory(config, params)()
        s = seed + 1000 * int("".join(ch for ch in pid if ch.isdigit())[-3:] or 0)
        w, t = adapter.run(pol, db, pid, session, r, s, train_session=train_session)
        lab = dict(config=config, db=db, r=r, session=session, participant=pid, **labels)
        for row in w:
            row.update(lab)
        for row in t:
            row.update(lab)
        W += w
        T += t
    return W, T


class LogWriter:
    """Appends window and trial rows to <name>_windows.csv.gz / <name>_trials.csv.gz condition by condition,
    so a long run never holds all rows in memory."""

    def __init__(self, out_dir, name, windows=True):
        os.makedirs(out_dir, exist_ok=True)
        self.paths = {"windows": os.path.join(out_dir, f"{name}_windows.csv.gz"),
                      "trials": os.path.join(out_dir, f"{name}_trials.csv.gz")}
        self.cols = {}
        self.keep_windows = windows
        for p in self.paths.values():
            if os.path.exists(p):
                os.remove(p)

    def add(self, W, T):
        for kind, rows in (("windows", W), ("trials", T)):
            if not rows or (kind == "windows" and not self.keep_windows):
                continue
            df = pd.DataFrame(rows)
            if kind not in self.cols:
                self.cols[kind] = list(df.columns)
            df = df.reindex(columns=self.cols[kind])
            df.to_csv(self.paths[kind], mode="a", index=False, header=not os.path.exists(self.paths[kind]),
                      compression="gzip")


# ---------------------------------------------------------------------------------------- tuning
TUNE_GRID = {                       # the only tuned parameter; every other value in Table III is fixed a priori
    "theta_a": ([0.10, 0.20, 0.30], LEVEL_NAMES[0]),
}


def tune(adapter, dev_pids, r, seed, base: Params | None = None, log=print) -> Params:
    """Tune on DEVELOPMENT participants only; objective = mean team utility of user-only (L0)."""
    p = base or Params()
    for name, (grid, config) in TUNE_GRID.items():
        scores = {}
        for val in grid:
            cand = replace(p, **{name: val})
            _, T = run_condition(adapter, config, cand, "DB2", dev_pids, "s1", r, seed)
            scores[val] = float(pd.DataFrame(T).groupby("participant").utility.mean().mean())
        best = max(scores, key=lambda v: (round(scores[v], 6), v == getattr(p, name)))   # ties -> default
        log(f"  tune {name:8s} on {config}: {scores} -> {best}")
        p = replace(p, **{name: best})
    if p.belief:
        p = tune_belief(adapter, dev_pids, r, seed, p, log)
    return p


BELIEF_GRID = dict(beta=[0.25, 0.5, 1.0], eps=[0.02, 0.05, 0.10])


def tune_belief(adapter, dev_pids, r, seed, p: Params, log=print) -> Params:
    """Choose the belief parameters (beta, eps) on DEVELOPMENT participants only. Objective, fixed in advance:
    lowest expected calibration error of the belief in active windows under user-only control, because the hold
    rule (Eq. 2) assumes a calibrated probability. No baseline or level utility enters the choice."""
    from .metrics import participant_summary
    scores = {}
    for beta in BELIEF_GRID["beta"]:
        for eps in BELIEF_GRID["eps"]:
            cand = replace(p, beta=beta, eps=eps)
            W, T = run_condition(adapter, LEVEL_NAMES[0], cand, "DB2", dev_pids, "s1", r, seed)
            s = participant_summary(pd.DataFrame(W), pd.DataFrame(T), cand.theta_a)
            scores[(beta, eps)] = float(s.ece.mean())
    best = min(scores, key=lambda k: (round(scores[k], 6), k != (p.beta, p.eps)))            # ties -> default
    log("  tune belief (beta, eps) by calibration error on user-only: "
        + ", ".join(f"{k}: {v:.3f}" for k, v in scores.items()) + f" -> {best}")
    return replace(p, beta=best[0], eps=best[1])


def freeze(params: Params, path: str, meta: dict):
    with open(path, "w") as f:
        json.dump(dict(params=params.to_dict(), frozen_at=_dt.datetime.now().isoformat(timespec="seconds"),
                       **meta), f, indent=2)


def load_frozen(path: str) -> Params:
    with open(path) as f:
        return Params(**json.load(f)["params"])


# ---------------------------------------------------------------------------------------- runs
def optional_participants(adapter, db, log=print):
    """Participants of a database that may not have been downloaded yet (DB3, DB6): empty list if absent."""
    try:
        return list(adapter.participants(db))
    except FileNotFoundError:
        log(f"  {db}: no recordings found, skipped. The paper will say that this part has not been run yet.")
        return []


def run_main(adapter, params, test_pids, r, seed, out_dir, log=print):
    L = LogWriter(out_dir, "main")
    for db, pids in (("DB2", test_pids), ("DB3", optional_participants(adapter, "DB3", log))):
        if not pids:
            continue
        for c in config_names():
            L.add(*run_condition(adapter, c, params, db, pids, "s1", r, seed))
        log(f"  main {db}: {len(pids)} participants x {len(config_names())} configurations")


def run_perwin(adapter, params, test_pids, r, seed, out_dir, log=print):
    """Ablation: the same held-out DB2 comparison with the belief switched off, so that every policy acts on
    single windows as in the first version of the analysis."""
    L = LogWriter(out_dir, "perwin")
    p = replace(params, belief=False)
    for c in config_names():
        L.add(*run_condition(adapter, c, p, "DB2", test_pids, "s1", r, seed))
    log(f"  single-window ablation DB2: {len(test_pids)} participants x {len(config_names())} configurations")


def run_raw(adapter, params, test_pids, r, seed, out_dir, log=print):
    """Ablation: no temperature scaling and no belief, i.e. the decoder exactly as in the interim analysis."""
    L = LogWriter(out_dir, "raw")
    p = replace(params, belief=False)
    base = getattr(adapter, "calibrate", True)
    try:
        adapter.calibrate = False
        for c in config_names():
            L.add(*run_condition(adapter, c, p, "DB2", test_pids, "s1", r, seed))
    finally:
        adapter.calibrate = base
    log(f"  uncalibrated single-window ablation DB2: {len(test_pids)} participants")


def run_sweep(adapter, params, test_pids, r_list, seed, out_dir, log=print):
    L = LogWriter(out_dir, "sweep")
    for r in r_list:
        for c in config_names() + [ABLATION]:
            L.add(*run_condition(adapter, c, params, "DB2", test_pids, "s1", r, seed))
        log(f"  sweep r={r}")


def run_drift(adapter, params, r, seed, out_dir, log=print):
    """DB6: decoder trained on day 1, tested on every available day. Participants without day 1 are skipped;
    a participant missing a later day is simply absent from that day."""
    sess = {p: adapter.sessions("DB6", p) for p in optional_participants(adapter, "DB6", log)}
    pids = [p for p in sess if "day1" in sess[p]]
    if not pids:                                      # DB6 not downloaded: leave no (stale) drift logs behind
        for kind in ("windows", "trials"):
            f = os.path.join(out_dir, f"drift_{kind}.csv.gz")
            if os.path.exists(f):
                os.remove(f)
        return
    L = LogWriter(out_dir, "drift")
    for day in sorted({s for p in pids for s in sess[p]}):
        ps = [p for p in pids if day in sess[p]]
        for c in [LEVEL_NAMES[l] for l in range(5)]:
            L.add(*run_condition(adapter, c, params, "DB6", ps, day, r, seed, train_session="day1"))
        log(f"  drift DB6 {day}: {len(ps)} participants (decoder trained on day1)")


def run_noise(adapter, params, test_pids, noise_list, r, seed, out_dir, log=print):
    """Injected decoder error (independent variable): Gaussian noise on z-scored features, SD in noise_list."""
    L = LogWriter(out_dir, "noise")
    base = getattr(adapter, "noise", 0.0)
    try:
        for nz in noise_list:
            adapter.noise = nz
            for c in config_names():
                W, T = run_condition(adapter, c, params, "DB2", test_pids, "s1", r, seed)
                for row in W:
                    row["noise"] = nz
                for row in T:
                    row["noise"] = nz
                L.add(W, T)
            log(f"  decoder noise sd={nz}")
    finally:
        adapter.noise = base


SENS = [                             # one-at-a-time variations around the frozen configuration
    ("harm x0.5", dict(harm_scale=0.5)), ("harm x2", dict(harm_scale=2.0)),
    ("c_w x0.5", dict(wait_scale=0.5)), ("c_w x2", dict(wait_scale=2.0)),
    ("tau=0.05", dict(tau=0.05)), ("tau=0.15", dict(tau=0.15)), ("tau=0.20", dict(tau=0.20)),
    ("theta_o=0.50", dict(theta_o=0.50)), ("theta_o=0.70", dict(theta_o=0.70)),
    ("rho_min=0.60", dict(rho_min=0.60)), ("rho_min=0.80", dict(rho_min=0.80)),
    ("theta_c=0.50", dict(theta_c=0.50)), ("theta_c=0.70", dict(theta_c=0.70)),
    ("informative context confidence", dict(ctx_informative=True)),
]


def run_sens(adapter, params, test_pids, r, seed, out_dir, log=print):
    """Sensitivity of the level comparison to the design values (trial logs only)."""
    L = LogWriter(out_dir, "sens", windows=False)
    base = dict(harm_scale=getattr(adapter, "harm_scale", 1.0), wait_scale=getattr(adapter, "wait_scale", 1.0),
                ctx_informative=getattr(adapter, "ctx_informative", False))
    try:
        for name, change in [("frozen", {})] + SENS:
            p = replace(params, **{k: v for k, v in change.items() if k in params.to_dict()})
            for k in ("harm_scale", "wait_scale", "ctx_informative"):
                setattr(adapter, k, change.get(k, base[k]))
            for c in [LEVEL_NAMES[l] for l in range(5)]:
                _, T = run_condition(adapter, c, p, "DB2", test_pids, "s1", r, seed, variant=name)
                L.add([], T)
            log(f"  sensitivity: {name}")
    finally:
        for k, v in base.items():
            setattr(adapter, k, v)


def save_qc(adapter, out_dir):
    rows = getattr(adapter, "qc_rows", None)
    if rows:
        pd.DataFrame(rows, columns=["db", "participant", "day", "kind", "issue"]).drop_duplicates().to_csv(
            os.path.join(out_dir, "qc.csv"), index=False)
