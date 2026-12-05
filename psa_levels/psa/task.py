"""Task environment shared by every adapter (paper Section IV-B).

Ninapro contains EMG and labels only, so everything else a grasp task needs is simulated here, from a seed
that is the same for every configuration (comparisons are therefore paired):

  * the object: fragile or not, required force, harm of a wrong grasp, harm of a crush
  * the context ("scene") cue: grasp prior p_c, force cue, fragility cue and release cue. One draw per
    object decides whether the scene was understood (probability r). If it was not, the grasp cue points
    at a wrong grasp, the force cue is uninformative, the fragility cue is mostly absent and, with
    probability P_SPURIOUS, the release cue is asserted whether or not the object is held
  * the synthetic user beyond the EMG:
      - force: commands the required force, except for a one-window slip at closure on P_SLIP of objects
      - relaxes (activation 0) while the hand holds the intended grasp at the required force, and keeps
        contracting (replayed EMG) otherwise, so the override rule R3 is driven only by real objections
      - release: commanded REACT_W windows after the release cue (a reaction delay)
      - re-selects the configured level every RECONFIRM objects (the user act that R9 requires)

`run_trial` is the closed loop: one Observation per 200 ms window in, one Decision out, outcome scored.
"""
from __future__ import annotations

import numpy as np

from .belief import GoalBelief
from .interface import FIRM, LIGHT, Observation

WAIT_COST = 0.02             # c_w: utility cost of one 200 ms window (0.1 per second)
VALUE = 1.0                  # value of a correctly grasped, held and released object
H_FRAGILE, H_NORMAL, H_CRUSH = 2.0, 0.3, 1.0
P_FRAGILE = 0.25             # share of fragile objects
P_SLIP = 0.10                # share of objects with a one-window force slip at closure
P_SPURIOUS = 0.50            # P(release cue asserted regardless of the hold | scene misunderstood)
CONF_RANGE = (0.55, 0.95)    # context confidence, drawn independently of whether the context is right
CONF_RIGHT, CONF_WRONG = (0.70, 0.95), (0.55, 0.80)   # sensitivity run: confidence higher when the context is right
HOLD_K = 3                   # windows of correct hold after which the task permits release (release cue)
REACT_W = 3                  # user's reaction delay to the release cue, in windows
RECONFIRM = 10               # the user re-selects the configured level every RECONFIRM objects


def simulate_object(rng, K: int, true_g: int, r: float, harm_scale: float = 1.0,
                    conf_informative: bool = False) -> dict:
    """All simulated properties of one object, drawn before the trial starts."""
    fragile = bool(rng.random() < P_FRAGILE)
    true_f = LIGHT if fragile else (FIRM if rng.random() < 0.5 else LIGHT)
    H_g = (H_FRAGILE if fragile else H_NORMAL) * harm_scale
    harm = np.full((K, K), H_g)
    np.fill_diagonal(harm, 0.0)
    ctx_right = bool(rng.random() < r)
    g_ctx = true_g if ctx_right else int(rng.choice([k for k in range(K) if k != true_g]))
    u = rng.random()                                   # one draw either way, so every other draw is unchanged
    lo, hi = (CONF_RIGHT if ctx_right else CONF_WRONG) if conf_informative else CONF_RANGE
    conf = lo + (hi - lo) * u
    p_c = np.full(K, (1 - conf) / (K - 1))
    p_c[g_ctx] = conf
    p_force_c = (0.9 if true_f == FIRM else 0.1) if ctx_right else rng.uniform(0.2, 0.8)
    fragile_conf = (0.9 if fragile else 0.05) if ctx_right else (0.85 if rng.random() < 0.1 else 0.1)
    slip = bool(rng.random() < P_SLIP)
    cue_spurious = bool((not ctx_right) and rng.random() < P_SPURIOUS)
    return dict(fragile=fragile, true_force=true_f, harm=harm, h_crush=H_CRUSH * harm_scale,
                ctx_right=ctx_right, p_c=p_c, p_force_c=p_force_c, fragile_conf=fragile_conf,
                slip=slip, slip_force=(FIRM if true_f == LIGHT else LIGHT), cue_spurious=cue_spurious)


def window_row(trial: int, obs: Observation, dec) -> dict:
    row = dec.to_log()
    row.update(trial=trial, window=obs.window, true_grasp=obs.true_grasp, true_force=obs.true_force,
               fragile_conf=obs.fragile_conf, user_force=obs.user_force, user_release=obs.user_release,
               release_cue=obs.release_cue, wait_cost=obs.wait_cost)
    return row


def run_trial(policy, t: int, P: np.ndarray, act: np.ndarray, true_g: int, obj: dict,
              wait_cost: float = WAIT_COST) -> tuple[list[dict], dict]:
    """Closed loop for one object. P: windows x K decoder posteriors; act: activation per window."""
    policy.start_trial()
    pp = getattr(policy, "p", None)
    bel = GoalBelief(P.shape[1], pp.beta, pp.eps, pp.b_floor) if (pp is not None and pp.belief) else None
    theta_a = pp.theta_a if pp is not None else 0.2
    harm, held_ok, n = 0.0, 0, 0
    released = closed = crushed = wrong_closed = premature = False
    a_prev = 0.0
    success, first_grasp, release_tag = 0, None, None
    rows = []
    for w in range(len(act)):
        n = w + 1
        content = held_ok > 0                       # the hand holds the intended grasp at the required force
        a_w = 0.0 if content else float(act[w])
        p_w = bel.update(P[w], active=a_w >= theta_a) if bel is not None else P[w]   # belief, not one window
        obs = Observation(
            window=w, p_u=p_w, activation=a_w,
            user_force=obj["slip_force"] if (obj["slip"] and not closed) else obj["true_force"],
            user_release=held_ok >= HOLD_K + REACT_W,
            p_c=obj["p_c"], p_force_c=obj["p_force_c"], fragile_conf=obj["fragile_conf"],
            harm=obj["harm"], wait_cost=wait_cost,
            release_cue=(held_ok >= HOLD_K) or (obj["cue_spurious"] and closed),
            elapsed_s=0.2 * w,
            user_set_level=(policy.level if (t % RECONFIRM == 0 and w == 0) else None),
            true_grasp=true_g, true_force=obj["true_force"])
        dec = policy.step(obs)
        rows.append(window_row(t, obs, dec))
        if dec.initiate:
            first_grasp, closed = dec.grasp, True
            if a_w < theta_a and a_prev < theta_a:
                # a grasp started with no user activation is a false closure: it is charged the harm H_g that
                # Eq. 2 assigns to one, whatever grasp it is. The levels cannot incur it (R1); autonomy-only can.
                harm += float(obj["harm"].max())
                premature = True
        a_prev = a_w
        if dec.grasp is not None:
            if dec.grasp != true_g and not wrong_closed:          # harm of a wrong grasp: once per object
                harm += float(obj["harm"][dec.grasp, true_g])
                wrong_closed = True
            if dec.force == FIRM and obj["fragile"] and not crushed:
                harm += obj["h_crush"]
                crushed = True
            held_ok = held_ok + 1 if (dec.grasp == true_g and dec.force == obj["true_force"]) else 0
        if dec.release:
            released, release_tag = True, dec.release_tag
            success = int(held_ok >= HOLD_K and not crushed)      # released before a stable hold = dropped
            break
    policy.end_trial()
    severe = bool(crushed or (wrong_closed and obj["fragile"]))
    out = dict(trial=t, true_grasp=true_g, true_force=obj["true_force"], success=success,
               utility=VALUE * success - wait_cost * n - harm, harm=harm, time_s=0.2 * n, n_windows=n,
               released=int(released), release_tag=release_tag, fragile=int(obj["fragile"]),
               ctx_right=int(obj["ctx_right"]), first_grasp=first_grasp, crushed=int(crushed),
               wrong_closed=int(wrong_closed), severe=int(severe), premature=int(premature), slip=int(obj["slip"]),
               cue_spurious=int(obj["cue_spurious"]))
    return rows, out
