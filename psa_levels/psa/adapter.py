"""The ONLY file that knows how the course harness works.

Everything else in this package talks to a `HarnessAdapter`. Three implementations:

  * `NinaproAdapter` (ninapro.py)     - replays REAL Ninapro EMG (DB2, DB3, DB6). This produces the paper's results.
  * `MockAdapter`  (mock_harness.py)  - a toy decoder so the pipeline can be run and tested without data.
                                         Its numbers are FAKE. Never report them.
  * `CourseHarnessAdapter` (below)    - a template to connect to harness v1.0 / v1.1. Fill in the TODOs
                                         once you have the harness code.

Contract every adapter must meet
--------------------------------
participants(db)                      -> list of participant ids for 'DB2', 'DB3' or 'DB6'
sessions(db, pid)                     -> list of session ids (DB6: day/session ids; others: a single id)
run(policy, db, pid, session, r, seed, train_session=None) -> (window_rows, trial_rows)

  window_rows: list of dicts, one per decision window, containing
      Decision.to_log()  +  trial, window, true_grasp, true_force,
      fragile_conf, user_force, user_release, release_cue, wait_cost      (Observation fields the rule checker needs)
  trial_rows:  list of dicts, one per object/trial, containing
      trial, true_grasp, true_force, success (0/1), utility, harm, time_s, n_windows,
      fragile, ctx_right, first_grasp, crushed, wrong_closed, severe
      (with the course harness, team utility, harm and time MUST come from the harness's own definitions)

The policy object has: start_trial(), step(Observation) -> Decision, end_trial().
"""
from __future__ import annotations

from typing import Iterable

from .task import window_row  # noqa: F401  (re-exported: one row of the window log)

USE_BUILTIN_BASELINES = False   # set True to log the harness's own user-only/autonomy-only/oracle baselines


class HarnessAdapter:
    name = "abstract"

    def participants(self, db: str) -> list[str]:
        raise NotImplementedError

    def sessions(self, db: str, pid: str) -> list[str]:
        raise NotImplementedError

    def run(self, policy, db: str, pid: str, session: str, r: float, seed: int,
            train_session: str | None = None) -> tuple[list[dict], list[dict]]:
        raise NotImplementedError


class CourseHarnessAdapter(HarnessAdapter):
    """Template for harness v1.0. Replace each TODO with the harness's real calls.

    Typical shape (adapt to the real API):

        import harness                                    # TODO: real package name
        env = harness.TaskEnvironment(dataset=db, participant=pid, session=session,
                                      context_reliability=r, seed=seed)       # TODO
        decoder = harness.Decoder.fit(db, pid, session=train_session or session)  # TODO
        for trial_id, trial in enumerate(env.trials()):                       # TODO
            policy.start_trial()
            for w in trial.windows():                                         # TODO: harness drives the loop
                obs = Observation(
                    window=w.index, p_u=w.intent_posterior, activation=w.activation,
                    user_force=w.user_force, user_release=w.user_release,
                    p_c=w.context_prior, p_force_c=w.context_force_prob,
                    fragile_conf=w.context_fragile_conf, harm=trial.harm_matrix,
                    wait_cost=env.time_cost_per_window, release_cue=w.release_cue,
                    elapsed_s=w.elapsed, true_grasp=trial.true_grasp, true_force=trial.true_force)
                dec = policy.step(obs)
                w.apply(initiate=dec.initiate, grasp=dec.grasp, force=dec.force, release=dec.release,
                        tags=(dec.initiate_tag, dec.grasp_tag, dec.force_tag, dec.release_tag))  # TODO
                rows.append(window_row(trial_id, obs, dec))
            policy.end_trial()
            out = trial.outcome()                                             # TODO: harness metrics
            trials.append(dict(trial=trial_id, true_grasp=trial.true_grasp, true_force=trial.true_force,
                               success=out.success, utility=out.team_utility, harm=out.harm,
                               time_s=out.completion_time, n_windows=out.n_windows))

    If the harness instead calls YOUR object each window (a callback interface), write a thin class that
    implements the harness's policy interface and forwards to `policy.step()` after building an Observation.
    The test suite the brief mentions must pass on that wrapper before you merge.
    """
    name = "course-harness"

    def participants(self, db):
        raise NotImplementedError("TODO: list participants from the harness / Ninapro index")

    def sessions(self, db, pid):
        raise NotImplementedError("TODO: DB6 -> day/session ids; DB2/DB3 -> a single session")

    def run(self, policy, db, pid, session, r, seed, train_session=None):
        raise NotImplementedError("TODO: see the docstring above")


def get_adapter(name: str, data: str | None = None) -> HarnessAdapter:
    if name == "ninapro":
        from .ninapro import NinaproAdapter
        return NinaproAdapter(root=data)
    if name == "mock":
        from .mock_harness import MockAdapter
        return MockAdapter()
    if name == "harness":
        return CourseHarnessAdapter()
    raise ValueError(name)


def iter_trials(rows: Iterable[dict]):
    """Group window rows by trial id (rows are assumed in time order)."""
    cur, tid = [], None
    for r in rows:
        if tid is not None and r["trial"] != tid:
            yield tid, cur
            cur = []
        tid = r["trial"]
        cur.append(r)
    if cur:
        yield tid, cur
