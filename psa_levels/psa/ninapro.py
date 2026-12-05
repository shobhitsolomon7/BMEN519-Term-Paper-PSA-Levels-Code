"""Ninapro replay adapter: runs the level policies on REAL recorded EMG (paper Sections IV-A to IV-C).

What is real and what is simulated
----------------------------------
REAL (from the Ninapro .mat files)
  * the intent posterior p_u in every 200 ms window: time-domain features of the recorded EMG -> a
    shrinkage LDA decoder trained on OTHER repetitions of the same participant (leave-one-repetition-out)
  * the activation level a_t (normalised EMG amplitude), which drives the R1 initiation gate
  * the true grasp (from `restimulus`)
SIMULATED (psa/task.py; seeded, identical for every configuration so comparisons are paired)
  * the object, the context cue, the harm values, and the synthetic user's force, release and level acts

Expected folder layout (unzip the per-subject zips from ninapro.hevs.ch anywhere under ROOT):
    ROOT/DB2/**/S1_E2_A1.mat ...           (exercise 2 = grasping and functional movements)
    ROOT/DB3/**/S1_E2_A1.mat ...
    ROOT/DB6/**/S1_D1_T1.mat ...           (subject, day 1-5, time of day 1-2)
Set ROOT with the environment variable NINAPRO_ROOT or `--data` in run_all.py.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
from collections import OrderedDict

import numpy as np

from .adapter import HarnessAdapter
from .task import WAIT_COST, run_trial, simulate_object

FS = 2000                    # Hz, Delsys Trigno in DB2, DB3 and DB6
WIN = 400                    # samples = 200 ms decision window
PRE_W = 3                    # windows of rest kept before movement onset (0.6 s)
REST_W = 4                   # rest windows per training segment used for the resting level (1.0-0.2 s before onset)
LDA_SHRINK = 0.10            # shrinkage of the pooled covariance toward a scaled identity
ZC_SSC_THR = 0.025           # ZC/SSC dead zone as a fraction of the channel's SD
MIN_SEG_S, LONG_SEG_S = 1.0, 8.0

# Exercise-2 grasps used for DB2/DB3, as 1-based positions within the exercise (names in the README).
# CHECK THESE AGAINST THE MOVEMENT FIGURE ON THE DB2 PAGE before the held-out run. DB6 uses all 7 grasps.
E2_GRASPS = [1, 3, 5, 10, 13, 15, 17, 18]
E2_FIRST_LABEL = 18          # DB2/DB3 label Exercise 2 as 18..40; files numbered 1..23 are handled too


# ------------------------------------------------------------------------------------- features
def td_features(x: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """Hudgins time-domain set per channel for one window x (WIN x C): log MAV, log WL, ZC rate, SSC rate."""
    x = np.asarray(x, float)
    mav = np.mean(np.abs(x), axis=0)
    dx = np.diff(x, axis=0)
    wl = np.sum(np.abs(dx), axis=0)
    zc = np.sum((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) >= thr), axis=0) / len(x)
    ssc = np.sum((dx[:-1] * dx[1:] < 0) & ((np.abs(dx[:-1]) >= thr) | (np.abs(dx[1:]) >= thr)), axis=0) / len(x)
    return np.concatenate([np.log(mav + 1e-8), np.log(wl + 1e-8), zc, ssc])


class ShrinkLDA:
    """Linear discriminant analysis with equal priors and a shrunk pooled covariance."""

    def fit(self, X: np.ndarray, y: np.ndarray, shrink: float = LDA_SHRINK):
        self.classes = np.unique(y)
        self.mu_x, self.sd_x = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu_x) / self.sd_x
        self.means = np.stack([Z[y == c].mean(0) for c in self.classes])
        R = Z - self.means[np.searchsorted(self.classes, y)]
        S = R.T @ R / max(len(Z) - len(self.classes), 1)
        S = (1 - shrink) * S + shrink * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
        self.Si = np.linalg.inv(S)
        return self

    def zscore(self, X):
        return (X - self.mu_x) / self.sd_x

    def posterior_z(self, Z: np.ndarray) -> np.ndarray:
        W = self.means @ self.Si                                       # K x d
        b = -0.5 * np.einsum("kd,kd->k", W, self.means)
        s = Z @ W.T + b
        s -= s.max(1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(1, keepdims=True)


TEMP_GRID = np.exp(np.linspace(np.log(0.5), np.log(20.0), 60))     # candidate temperatures


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling: the T that minimises the negative log-likelihood of p**(1/T) (renormalised) on
    calibration windows. T > 1 softens an overconfident decoder; T = 1 leaves it unchanged."""
    if len(P) == 0:
        return 1.0
    logp = np.log(np.clip(P, 1e-300, 1.0))
    best, best_nll = 1.0, np.inf
    for T in TEMP_GRID:
        s = logp / T
        s = s - s.max(1, keepdims=True)
        lz = s - np.log(np.exp(s).sum(1, keepdims=True))
        nll = -lz[np.arange(len(y)), y].mean()
        if nll < best_nll - 1e-12:
            best, best_nll = float(T), nll
    return best


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    if abs(T - 1.0) < 1e-9:
        return P
    s = np.log(np.clip(P, 1e-300, 1.0)) / T
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


# ------------------------------------------------------------------------------------- data access
def _load_mat(path):
    """Returns emg (float32), label, repetition and whether the relabelled variables were available."""
    from scipy.io import loadmat
    names = ["emg", "restimulus", "rerepetition", "stimulus", "repetition"]
    try:
        m = loadmat(path, variable_names=names)
    except NotImplementedError:                                    # MATLAB v7.3 file, stored as HDF5
        try:
            import h5py
        except ImportError as e:
            raise RuntimeError(f"{path} is a MATLAB v7.3 file: run `pip install h5py` and start again") from e
        with h5py.File(path, "r") as f:
            m = {k: np.array(f[k]).T for k in names if k in f}     # HDF5 stores MATLAB arrays transposed
    if "emg" not in m:
        raise RuntimeError(f"{path}: no variable named 'emg'; is this a Ninapro recording?")
    emg = np.asarray(m["emg"], np.float32)
    relabelled = "restimulus" in m and "rerepetition" in m
    lab = np.asarray(m["restimulus" if relabelled else "stimulus"]).ravel().astype(int)
    rep = np.asarray(m["rerepetition" if relabelled else "repetition"]).ravel().astype(int)
    n = min(len(emg), len(lab), len(rep))
    return emg[:n], lab[:n], rep[:n], relabelled


def _segments(lab, rep):
    """Contiguous runs of one non-zero label: list of (label, repetition, start, end). Runs of the same label
    and repetition separated by less than 1 s of rest are merged (a relabelling split, not two movements)."""
    lab = np.asarray(lab)
    change = np.flatnonzero(np.diff(lab) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(lab)]])
    out = []
    for a, b in zip(starts, ends):
        if lab[a] == 0:
            continue
        seg = [int(lab[a]), int(rep[a]), int(a), int(b)]
        if out and out[-1][0] == seg[0] and out[-1][1] == seg[1] and a - out[-1][3] < FS:
            out[-1][3] = int(b)
        else:
            out.append(seg)
    return [tuple(s) for s in out]


def channel_qc(emg):
    """Flags empty, flat, saturated or non-finite channels. Returns (good_mask, list of issue strings)."""
    issues, good = [], np.ones(emg.shape[1], bool)
    sd = np.nanstd(emg, axis=0)
    med = np.median(sd[sd > 0]) if np.any(sd > 0) else 0.0
    for c in range(emg.shape[1]):
        col = emg[:, c]
        if not np.all(np.isfinite(col)):
            good[c] = False; issues.append(f"ch{c + 1}: non-finite samples")
        elif sd[c] < 1e-9:
            good[c] = False; issues.append(f"ch{c + 1}: empty (constant)")
        elif med > 0 and sd[c] < 0.01 * med:
            good[c] = False; issues.append(f"ch{c + 1}: flat")
        else:
            peak = np.max(np.abs(col))
            if np.mean(np.abs(col) >= 0.999 * peak) > 0.01:
                good[c] = False; issues.append(f"ch{c + 1}: saturated")
    return good, issues


class _Recording:
    """One participant-session: EMG, labels, segments and quality checks."""

    def __init__(self, paths, grasp_positions=None):
        offset, segs, emgs = 0, [], []
        self.qc: list[tuple[str, str]] = []                               # (kind, message)
        for k, p in enumerate(paths):
            e, l, r, relabelled = _load_mat(p)
            if not relabelled:
                self.qc.append(("label", f"{os.path.basename(p)}: restimulus/rerepetition missing, "
                                         f"used stimulus/repetition"))
            for (g, rep, a, b) in _segments(l, r):
                segs.append((g, rep + 100 * k, a + offset, b + offset))   # file k keeps its own repetitions
            emgs.append(e)
            offset += len(l)
        self.emg = np.vstack(emgs)
        present = sorted({s[0] for s in segs})
        if grasp_positions is not None:                                   # positions within the exercise
            base = E2_FIRST_LABEL if (present and min(present) >= E2_FIRST_LABEL) else 1
            wanted = [base + i - 1 for i in grasp_positions]
        else:
            wanted = present
        self.labels = [g for g in wanted if g in present]
        for g in wanted:
            if g not in present:
                self.qc.append(("label", f"label {g}: movement not recorded for this participant"))
        self.good, ch_issues = channel_qc(self.emg)
        self.qc += [("channel", m) for m in ch_issues]
        keep = []
        for (g, rep, a, b) in segs:
            if g not in self.labels:
                continue
            dur = (b - a) / FS
            if dur < MIN_SEG_S:
                self.qc.append(("segment", f"label {g} rep {rep}: {dur:.2f} s < {MIN_SEG_S:.0f} s, excluded"))
                continue
            if dur > LONG_SEG_S:
                self.qc.append(("long", f"label {g} rep {rep}: {dur:.2f} s > {LONG_SEG_S:.0f} s, kept"))
            keep.append((g, rep, a, b))
        self.segs = keep
        self.qc.append(("info", f"{int(self.good.sum())} of {self.emg.shape[1]} channels used; "
                                f"{len(keep)} segments kept; {len(self.labels)} grasps"))
        self.sd = np.std(self.emg, axis=0, dtype=np.float64) + 1e-12

    def windows(self, a, b, pre=0):
        start = max(0, a - pre * WIN)
        return [(s, s + WIN) for s in range(start, b - WIN + 1, WIN)]


# ------------------------------------------------------------------------------------- adapter
class NinaproAdapter(HarnessAdapter):
    name = "ninapro"

    def __init__(self, root=None, cache_dir=None):
        self.root = root or os.environ.get("NINAPRO_ROOT", "ninapro_data")
        self.cache_dir = cache_dir or os.path.join(self.root, "_psa_cache")
        self.noise = 0.0             # injected decoder error: SD of Gaussian noise on z-scored features
        self.harm_scale = 1.0        # sensitivity analysis: multiplies every harm value
        self.wait_scale = 1.0        # sensitivity analysis: multiplies the waiting cost c_w
        self.calibrate = True        # temperature-scale the decoder output (False: the uncalibrated ablation)
        self.ctx_informative = False  # sensitivity analysis: context confidence higher when the context is right
        self.qc_rows: list[dict] = []
        self._mem: dict = {}
        self._recs: OrderedDict = OrderedDict()      # at most two raw recordings in memory at a time
        self._files = {db: self._index(db) for db in ("DB2", "DB3", "DB6")}

    # -------------------------------------------------- file index
    def _index(self, db):
        out: dict = {}
        pat = "S*_E2_A1.mat" if db in ("DB2", "DB3") else "S*_D*_T*.mat"
        seen = set()
        for p in sorted(glob.glob(os.path.join(self.root, db, "**", pat), recursive=True)):
            m = re.match(r"S(\d+)_(?:E2_A1|D(\d)_T(\d))\.mat$", os.path.basename(p))
            if not m or os.path.basename(p) in seen:               # skip a second copy of the same file
                continue
            seen.add(os.path.basename(p))
            pid = f"{db}_S{int(m.group(1)):02d}"
            if db == "DB6":
                out.setdefault(pid, {}).setdefault(int(m.group(2)), []).append(p)
            else:
                out.setdefault(pid, {})[1] = [p]
        for pid in out:
            for d in out[pid]:
                out[pid][d].sort()
        return out

    def participants(self, db):
        pids = sorted(self._files[db])
        if not pids:
            raise FileNotFoundError(f"No {db} files under {self.root}/{db}. See the module docstring.")
        return pids

    def sessions(self, db, pid):
        return [f"day{d}" for d in sorted(self._files[db][pid])] if db == "DB6" else ["s1"]

    # -------------------------------------------------- decoding (cached)
    def _rec(self, db, pid, day=1):
        key = (db, pid, day)
        if key in self._recs:
            self._recs.move_to_end(key)
            return self._recs[key]
        rec = _Recording(self._files[db][pid][day], E2_GRASPS if db in ("DB2", "DB3") else None)
        for kind, msg in rec.qc:
            self.qc_rows.append(dict(db=db, participant=pid, day=day, kind=kind, issue=msg))
        self._recs[key] = rec
        while len(self._recs) > 2:
            self._recs.popitem(last=False)
        return rec

    def _feats(self, rec, a, b, good, pre=0):
        thr = ZC_SSC_THR * rec.sd[good]
        return np.stack([td_features(rec.emg[s:e][:, good], thr) for s, e in rec.windows(a, b, pre)])

    def _mav(self, rec, a, b, good, pre=0):
        return np.stack([np.mean(np.abs(rec.emg[s:e][:, good]), 0, dtype=np.float64)
                         for s, e in rec.windows(a, b, pre)])

    def _rest_mav(self, rec, a, good):
        """MAV per channel in the REST_W windows that end one window before a labelled movement onset."""
        starts = [s for s in range(a - (REST_W + 1) * WIN, a - 2 * WIN + 1, WIN) if s >= 0]
        if not starts:
            return np.empty((0, int(good.sum())))
        return np.stack([np.mean(np.abs(rec.emg[s:s + WIN][:, good]), 0, dtype=np.float64) for s in starts])

    def _trials_for(self, train_rec, train_segs, test_rec, test_segs, rng_noise):
        if not train_segs or not test_segs:
            return []
        good = train_rec.good & test_rec.good                     # channels usable in both recordings
        X = np.vstack([self._feats(train_rec, a, b, good) for (_, _, a, b) in train_segs])
        y = np.concatenate([[g] * len(train_rec.windows(a, b)) for (g, _, a, b) in train_segs])
        lda = ShrinkLDA().fit(X, y)
        temp = self._temperature(train_rec, train_segs, good)
        # activation: EMG amplitude above each channel's resting level, summed over channels, relative to the
        # 90th percentile of the same quantity over the training movement windows (rest -> about 0)
        rest_w = np.vstack([self._rest_mav(train_rec, a, good) for (_, _, a, _) in train_segs])
        rest = np.median(rest_w, axis=0) if len(rest_w) else np.zeros(int(good.sum()))

        def amplitude(mav):
            return np.maximum(mav - rest, 0.0).sum(axis=1)

        ref = np.percentile(np.concatenate([amplitude(self._mav(train_rec, a, b, good))
                                            for (_, _, a, b) in train_segs]), 90) + 1e-12
        out = []
        for (g, rep, a, b) in test_segs:
            if g not in lda.classes:
                continue
            Z = lda.zscore(self._feats(test_rec, a, b, good, pre=PRE_W))
            if self.noise > 0:
                Z = Z + rng_noise.normal(0.0, self.noise, Z.shape)
            act = amplitude(self._mav(test_rec, a, b, good, pre=PRE_W)) / ref
            out.append(dict(true=int(np.searchsorted(lda.classes, g)), p_u=lda.posterior_z(Z),
                            act=np.clip(act, 0, 1.5), rep=rep, label=g, temp=temp))
        return out

    def _temperature(self, train_rec, train_segs, good) -> float:
        """Temperature for this decoder, fitted on TRAINING data only: the last training repetition is held
        out, an LDA is trained on the other training repetitions, and T is fitted on the held-out one. The
        repetition being decoded is never seen."""
        reps = sorted({s[1] for s in train_segs})
        if len(reps) < 2:
            return 1.0
        cal = [s for s in train_segs if s[1] == reps[-1]]
        fit = [s for s in train_segs if s[1] != reps[-1]]
        X = np.vstack([self._feats(train_rec, a, b, good) for (_, _, a, b) in fit])
        y = np.concatenate([[g] * len(train_rec.windows(a, b)) for (g, _, a, b) in fit])
        inner = ShrinkLDA().fit(X, y)
        cal = [s for s in cal if s[0] in inner.classes]
        if not cal:
            return 1.0
        Pc = np.vstack([inner.posterior_z(inner.zscore(self._feats(train_rec, a, b, good))) for (_, _, a, b) in cal])
        yc = np.concatenate([[int(np.searchsorted(inner.classes, g))] * len(train_rec.windows(a, b))
                             for (g, _, a, b) in cal])
        return fit_temperature(Pc, yc)

    def _decoded(self, db, pid, session, train_session):
        key = ("dec", db, pid, session, train_session, round(self.noise, 3))
        if key in self._mem:
            return self._mem[key]
        path = None
        if self.cache_dir:
            h = hashlib.md5((repr(key[1:]) + repr(E2_GRASPS) + "v4").encode()).hexdigest()[:16]
            path = os.path.join(self.cache_dir, f"{h}.npz")
            if os.path.exists(path):
                z = np.load(path, allow_pickle=True)
                self._mem[key] = list(z["trials"])
                self.qc_rows += list(z["qc"])
                return self._mem[key]
        n_qc = len(self.qc_rows)
        rng_noise = np.random.default_rng(int(hashlib.md5(repr(key).encode()).hexdigest()[:8], 16))
        trials = []
        if db in ("DB2", "DB3"):                               # leave-one-repetition-out
            rec = self._rec(db, pid)
            for r in sorted({s[1] for s in rec.segs}):
                trials += self._trials_for(rec, [s for s in rec.segs if s[1] != r], rec,
                                           [s for s in rec.segs if s[1] == r], rng_noise)
        else:                                                  # DB6: decoder from day 1
            day = int(session[3:])
            d1 = self._rec(db, pid, 1)
            if day == 1:                                       # within day: T1 -> T2 and T2 -> T1
                for tr_k, te_k in ((0, 1), (1, 0)):
                    trials += self._trials_for(d1, [s for s in d1.segs if s[1] // 100 == tr_k], d1,
                                               [s for s in d1.segs if s[1] // 100 == te_k], rng_noise)
            else:
                dn = self._rec(db, pid, day)
                trials += self._trials_for(d1, d1.segs, dn, dn.segs, rng_noise)
        self._mem[key] = trials
        if path:
            os.makedirs(self.cache_dir, exist_ok=True)
            np.savez_compressed(path, trials=np.array(trials, dtype=object),
                                qc=np.array(self.qc_rows[n_qc:], dtype=object))
        return trials

    # -------------------------------------------------- closed-loop replay
    def run(self, policy, db, pid, session, r, seed, train_session=None):
        trials = self._decoded(db, pid, session, train_session)
        order = np.random.default_rng(seed).permutation(len(trials))
        windows, out = [], []
        for t, idx in enumerate(order):
            tr = trials[idx]
            obj = simulate_object(np.random.default_rng([seed, t]), tr["p_u"].shape[1], tr["true"], r,
                                  self.harm_scale, self.ctx_informative)
            T = float(tr.get("temp", 1.0)) if self.calibrate else 1.0
            w, o = run_trial(policy, t, apply_temperature(tr["p_u"], T), tr["act"], tr["true"], obj,
                             WAIT_COST * self.wait_scale)
            o.update(rep=tr["rep"], label=tr["label"], noise=self.noise, temp=T)
            windows += w
            out.append(o)
        return windows, out
