"""MOCK data source: a toy decoder for testing the pipeline without any Ninapro files.

!!! THE NUMBERS THIS PRODUCES ARE FAKE. DO NOT REPORT THEM IN THE PAPER. !!!

It replaces only the EMG decoder (random logits with a participant-specific separability). The task
environment (objects, context cue, synthetic user, utility) is the same `psa.task` code the Ninapro adapter
uses, so every policy, rule check, metric, statistic and figure can be exercised end to end.
"""
from __future__ import annotations

import zlib

import numpy as np

from .adapter import HarnessAdapter
from .task import WAIT_COST, run_trial, simulate_object

K = 6                    # grasps
TRIALS = 40              # objects per participant per condition
MAX_W = 28               # windows per object (5.6 s, as a DB2 repetition with its 0.6 s lead-in)


def _softmax(x, temp=1.0):
    z = np.exp((x - x.max(axis=-1, keepdims=True)) / temp)
    return z / z.sum(axis=-1, keepdims=True)


class MockAdapter(HarnessAdapter):
    name = "mock"
    N = {"DB2": 40, "DB3": 11, "DB6": 10}

    def __init__(self):
        self.noise = 0.0                              # injected decoder error (lowers separability)
        self.harm_scale = 1.0
        self.wait_scale = 1.0
        self.calibrate = True                         # mock stand-in for temperature scaling
        self.ctx_informative = False
        self.qc_rows: list[dict] = []

    def participants(self, db):
        return [f"{db}_S{i + 1:02d}" for i in range(self.N[db])]

    def sessions(self, db, pid):
        return [f"day{d}" for d in range(1, 6)] if db == "DB6" else ["s1"]

    def _d(self, db, pid, session, train_session):
        """Participant-level decoder quality (separability)."""
        rng = np.random.default_rng(zlib.crc32(f"{db}/{pid}".encode()))
        d = rng.normal(2.2 if db != "DB3" else 1.5, 0.3)
        if db == "DB6" and train_session and session != train_session:
            d -= 0.25 * (int(session[3:]) - int(train_session[3:]))     # electrode shift / fatigue drift
        return max(d - 0.8 * self.noise, 0.3)

    def run(self, policy, db, pid, session, r, seed, train_session=None):
        d = self._d(db, pid, session, train_session)
        windows, trials = [], []
        for t in range(TRIALS):
            rng = np.random.default_rng([seed, t, zlib.crc32(f"{db}/{pid}/{session}".encode())])
            true_g = int(rng.integers(K))
            obj = simulate_object(np.random.default_rng([seed, t]), K, true_g, r, self.harm_scale,
                                  self.ctx_informative)
            onset = 3 + int(rng.integers(0, 2))               # lead-in before the user's EMG rises
            ramp = np.clip((np.arange(MAX_W) - onset + 1) / 3.0, 0.0, 1.0)   # separability builds up over 0.6 s
            logits = rng.normal(0, 1.0, (MAX_W, K))
            logits[:, true_g] += d * ramp
            temp = 1.0 if self.calibrate else 0.6             # uncalibrated: overconfident by construction
            P = _softmax(logits, temp=temp)
            act = np.where(np.arange(MAX_W) < onset, 0.03, 0.6) + rng.normal(0, 0.02, MAX_W)
            w, tr = run_trial(policy, t, P, np.clip(act, 0, 1.5), true_g, obj, WAIT_COST * self.wait_scale)
            tr.update(noise=self.noise, temp=1.0 / temp if self.calibrate else 1.0)
            windows += w
            trials.append(tr)
        return windows, trials
