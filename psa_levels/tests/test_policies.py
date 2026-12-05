"""Unit tests. Run:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from psa.baselines import AutonomyOnly, Oracle, SimpleBlend, conf_blend
from psa.interface import FIRM, LIGHT, Observation, Params
from psa.metrics import reliance
from psa.mock_harness import MockAdapter
from psa.policies import LevelPolicy, ali, expected_harm
from psa.rules import check_all
from psa.runner import LEVEL_NAMES, factory
from psa.stats import cohen_kappa, holm
from psa.task import HOLD_K, run_trial, simulate_object

K = 4
BOOLS = ("initiate", "release", "hold", "override_fired", "force_override_fired", "level_change_cue",
         "level_change_by_user")


def obs(w=0, p_u=(0.45, 0.38, 0.12, 0.05), p_c=(0.10, 0.70, 0.15, 0.05), act=0.5, harm=0.3, wait=0.02,
        user_force=LIGHT, user_release=False, fragile=0.05, cue=False, **kw):
    H = np.full((K, K), harm); np.fill_diagonal(H, 0)
    return Observation(window=w, p_u=np.array(p_u), activation=act, user_force=user_force,
                       user_release=user_release, p_c=np.array(p_c), p_force_c=0.2, fragile_conf=fragile,
                       harm=H, wait_cost=wait, release_cue=cue, **kw)


def frame(rows):
    df = pd.DataFrame(rows)
    for c in BOOLS:
        df[c] = df[c].astype(bool)
    return df


# ------------------------------------------------------------------ definitions
def test_ali_definition():
    p = np.array([0.45, 0.38, 0.12, 0.05])
    assert ali(p, 0) == 0
    assert ali(p, 1) == pytest.approx(0.07)


def test_expected_harm_eq1():
    H = np.array([[0, 3.0], [1.0, 0]])
    p = np.array([0.6, 0.4])
    assert expected_harm(p, H, 0) == pytest.approx(1.2)
    assert expected_harm(p, H, 1) == pytest.approx(0.6)


def test_hold_threshold_equals_cost_ratio():
    """Eq. 2: theta_h = 1 - c_w/H_g equals p* = C_FP / (C_FP + C_FN) with C_FP = H_g - c_w, C_FN = c_w."""
    for H_g, c_w in ((0.3, 0.02), (2.0, 0.02), (0.3, 0.04)):
        assert 1 - c_w / H_g == pytest.approx((H_g - c_w) / ((H_g - c_w) + c_w))


def test_conf_blend_matches_published_rule():
    p_u, p_c = np.array([0.7, 0.0, 0.3, 0.0]), np.array([0.05, 0.05, 0.85, 0.05])
    a = 0.85 / (0.85 + 0.70)
    assert conf_blend(p_u, p_c) == pytest.approx((1 - a) * p_u + a * p_c)
    assert int(np.argmax(conf_blend(p_u, p_c))) == 2


# ------------------------------------------------------------------ rules in the policy
def test_R1_no_start_without_activation():
    assert not LevelPolicy(0).step(obs(act=0.0)).initiate


def test_L0_executes_user_top():
    d = LevelPolicy(0).step(obs())
    assert d.initiate and d.grasp == 0 and d.grasp_tag == "U"


def test_L2_feasible_set_and_preshape():
    pol = LevelPolicy(2, Params(tau=0.10))
    d0 = pol.step(obs(w=0, harm=0.0))         # context prefers grasp 1, inside the feasible set
    assert d0.preshape == 1 and not d0.initiate  # R7: pre-shape first
    d1 = pol.step(obs(w=1, harm=0.0))
    assert d1.initiate and d1.grasp == 1 and d1.grasp_tag == "B"
    assert d1.sel_ali <= 0.10 + 1e-9 and d1.sel_g_u == 0


def test_L2_cannot_leave_feasible_set():
    pol = LevelPolicy(2, Params(tau=0.10))
    pc = (0.05, 0.10, 0.80, 0.05)               # context wants grasp 2, outside the set
    pol.step(obs(w=0, p_c=pc, harm=0.0))
    d = pol.step(obs(w=1, p_c=pc, harm=0.0))
    assert d.grasp in (0, 1)


def test_L2_never_contradicts_a_confident_user():
    """A feasible alternative needs c_u <= (1 + tau)/2 = 0.55 < theta_o, so L2 cannot trigger R3 at closure."""
    rng = np.random.default_rng(0)
    p = Params()
    for _ in range(2000):
        pu, pc = rng.dirichlet(np.ones(K) * 0.5), rng.dirichlet(np.ones(K) * 0.5)
        g, _tag = LevelPolicy(2, p)._select(obs(p_u=pu, p_c=pc), int(np.argmax(pu)), float(pu.max()))
        if g != int(np.argmax(pu)):
            assert pu.max() <= (1 + p.tau) / 2 + 1e-12 < p.theta_o


def test_L1_hold_rule_eq2_and_limit():
    p = Params(T_h=5)
    pol = LevelPolicy(1, p)
    holds = 0
    for w in range(10):
        d = pol.step(obs(w=w, harm=5.0, wait=0.1))   # egg: E[H] = 0.55*5 >> c_w
        holds += d.hold
        if d.initiate:
            break
    assert holds == 5 and d.initiate and d.grasp == 0   # after T_h the decision reverts to the user


def test_only_L1_holds():
    for level in (0, 2, 3, 4):
        pol = LevelPolicy(level)
        assert not any(pol.step(obs(w=w, harm=5.0)).hold for w in range(4))


def test_R3_override_needs_an_active_user():
    pc, want0 = (0.05, 0.05, 0.85, 0.05), (0.80, 0.10, 0.05, 0.05)
    pol = LevelPolicy(3)
    for w in range(2):                          # pre-shape then close on context grasp 2
        d = pol.step(obs(w=w, p_u=want0, p_c=pc, harm=0.0))
    assert d.initiate and d.grasp == 2 and d.grasp_tag == "A"
    relaxed = [pol.step(obs(w=2 + i, p_u=want0, p_c=pc, harm=0.0, act=0.0)).override_fired for i in range(4)]
    assert not any(relaxed) and pol.grasp == 2                     # no muscle activity: no override
    active = [pol.step(obs(w=6 + i, p_u=want0, p_c=pc, harm=0.0)).override_fired for i in range(2)]
    assert active == [False, True] and pol.grasp == 0              # fires after exactly k_o = 2 windows


def test_R5_floor_is_absent_at_L0_and_present_above():
    assert LevelPolicy(0).step(obs(p_u=(0.97, 0.01, 0.01, 0.01), user_force=FIRM, fragile=0.95)).force == FIRM
    for level in (1, 2, 3, 4):
        d = LevelPolicy(level).step(obs(p_u=(0.97, 0.01, 0.01, 0.01), p_c=(0.85, 0.05, 0.05, 0.05),
                                        user_force=FIRM, fragile=0.95))
        assert d.initiate and d.force == LIGHT and d.force_tag == "A"


def test_R6_estimate_counts_unseen_objects_at_the_prior():
    pol = LevelPolicy(3)
    assert pol.rho_hat == pytest.approx(0.80)
    pol._ctx_hits.append(0.0)
    assert pol.rho_hat == pytest.approx(0.72)           # one miss: still inside the design domain
    pol._ctx_hits.append(0.0)
    assert pol.rho_hat == pytest.approx(0.64)           # two misses: below rho_min = 0.70
    pol.start_trial()
    d = pol.step(obs())
    assert pol.active == 2 and d.level_change == 2 and d.level_change_cue


def test_unreleased_object_counts_as_context_miss():
    pol = LevelPolicy(3)
    pol.start_trial()
    for w in range(3):
        pol.step(obs(w=w, p_c=(0.05, 0.05, 0.85, 0.05), harm=0.0, act=0.5 if w < 2 else 0.0))
    pol.end_trial()
    assert list(pol._ctx_hits) == [0.0]


# ------------------------------------------------------------------ baselines and task
def test_autonomy_only_starts_without_user():
    d = AutonomyOnly().step(obs(act=0.0, p_c=(0.9, 0.05, 0.03, 0.02)))
    assert d.initiate and d.initiate_tag == "A"


def test_simple_blend_differs_from_L2_only_in_selection():
    egg = dict(p_u=(0.70, 0.0, 0.30, 0.0), p_c=(0.05, 0.05, 0.85, 0.05), harm=0.0)
    b, l2 = SimpleBlend(), LevelPolicy(2)
    assert b.step(obs(w=0, **egg)).preshape == 2 and l2.step(obs(w=0, **egg)).grasp == 0
    assert b.level == 2 and b.p == l2.p


def _one(policy, r=0.8, seed=3, t=1, right=True, K_=6):
    rng = np.random.default_rng(seed)
    true_g = 2
    P = np.full((28, K_), 0.02 / (K_ - 1)); P[:, true_g if right else 0] = 0.98
    act = np.where(np.arange(28) < 3, 0.02, 0.6)
    obj = simulate_object(rng, K_, true_g, r)
    return run_trial(policy, t, P, act, true_g, obj), obj


def test_oracle_is_an_upper_bound_on_every_object():
    for seed in range(60):
        (_, o), obj = _one(Oracle(), seed=seed)
        assert o["success"] == 1 and o["n_windows"] == 3 + HOLD_K + 1 and o["harm"] == 0   # waits for the user (onset = 3)
        for cfg in list(LEVEL_NAMES.values()) + ["Simple blend", "Autonomy-only"]:
            (_, x), _obj = _one(factory(cfg, Params())(), seed=seed)
            assert x["utility"] <= o["utility"] + 1e-12


def test_user_relaxes_once_the_intended_grasp_is_held():
    """After a correct closure the synthetic user's activation is 0, so R3 cannot fire on later decoder output."""
    (rows, o), _obj = _one(LevelPolicy(0), seed=1)
    df = pd.DataFrame(rows)
    after = df[df.window > df[df.initiate].window.iloc[0] + 1]
    assert o["success"] in (0, 1) and (after.activation == 0).all() and not df.override_fired.any()


def test_wrong_grasp_harm_is_charged_once():
    (_, o), obj = _one(LevelPolicy(0), seed=5, right=False)
    assert o["wrong_closed"] == 1 and o["harm"] <= obj["harm"].max() + obj["h_crush"] + 1e-12


def test_reliance_uses_disagreement_decisions_only():
    init = pd.DataFrame(dict(g_c=[1, 1, 2, 2, 0], sel_g_u=[0, 0, 0, 0, 0], grasp=[1, 0, 2, 2, 0],
                             true_grasp=[1, 1, 0, 2, 0]))
    out = reliance(init)                       # 4 disagreements: context right on 3 (followed twice), wrong on 1 (followed)
    assert out["n_disagree"] == 4 and out["UR"] == pytest.approx(1 / 3) and out["OR"] == pytest.approx(1.0)
    assert out["DRG"] == pytest.approx(1 - 1 / 3 - 1.0)


# ------------------------------------------------------------------ statistics
def test_holm_example_from_guide():
    out = holm(dict(H1=0.004, H2=0.006, H3=0.030, H4=0.040, H5=0.100, H6=0.200))
    assert out["H1"]["reject"] and out["H2"]["reject"] and not out["H3"]["reject"]


def test_kappa_example_from_guide():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)


# ------------------------------------------------------------------ rule checker on closed-loop logs
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("r", [0.5, 0.9])
def test_zero_rule_violations_on_mock(level, r):
    ad, p = MockAdapter(), Params()
    w, _ = ad.run(LevelPolicy(level, p), "DB2", "DB2_S01", "s1", r, seed=1)
    counts = check_all(frame(w), p)
    assert sum(counts.values()) == 0, counts


def test_rule_checker_detects_a_broken_policy():
    """A policy that ignores the R1 gate must be caught from the logs alone."""
    class NoGate(LevelPolicy):
        def _step_open(self, obs, dec, *a):
            real = obs.activation
            self.prev_activation = 1.0
            obs.activation = 1.0
            super()._step_open(obs, dec, *a)
            obs.activation = real
            dec.activation, dec.activation_prev = real, 0.0
    ad, p = MockAdapter(), Params()
    w, _ = ad.run(NoGate(0, p), "DB2", "DB2_S01", "s1", 0.8, seed=1)
    assert check_all(frame(w), p)["R1"] > 0


def test_goal_belief_matches_course_example_10_3():
    """Chapter 10, Example 10.3: three updates from (0.33, 0.33, 0.34) give (0.776, 0.207, 0.018)."""
    import numpy as np
    from psa.belief import GoalBelief
    b = GoalBelief(3, beta=1.0, eps=0.0, floor=0.0)
    b.b = np.array([0.33, 0.33, 0.34])
    out = [b.update(np.array(l)).copy() for l in ([0.50, 0.30, 0.20], [0.60, 0.30, 0.10], [0.45, 0.40, 0.15])]
    assert np.allclose(out[0], [0.497, 0.298, 0.205], atol=1e-3)
    assert np.allclose(out[2], [0.776, 0.207, 0.018], atol=1.5e-3)


def test_goal_belief_rest_is_no_evidence_and_floor_limits_inertia():
    import numpy as np
    from psa.belief import GoalBelief
    b = GoalBelief(4, beta=1.0, eps=0.05, floor=0.01)
    for _ in range(20):
        b.update(np.array([0.97, 0.01, 0.01, 0.01]))
    assert b.b.min() >= 0.009 and abs(b.b.sum() - 1) < 1e-9
    top = b.b[0]
    b.update(np.array([0.01, 0.97, 0.01, 0.01]), active=False)      # rest: the belief only relaxes
    assert b.b[0] < top and b.b.argmax() == 0
    n = 0
    while b.b.argmax() != 1:                                         # the user changes their mind
        b.update(np.array([0.05, 0.85, 0.05, 0.05])); n += 1
    assert n <= 3


def test_temperature_scaling_softens_an_overconfident_decoder():
    import numpy as np
    from psa.ninapro import apply_temperature, fit_temperature
    rng = np.random.default_rng(0)
    K, n = 4, 4000
    y = rng.integers(K, size=n)
    logits = rng.normal(0, 1, (n, K))
    logits[np.arange(n), y] += 1.0                      # true calibrated logits
    over = np.exp(3 * logits); over /= over.sum(1, keepdims=True)      # reported 3x too sharp
    T = fit_temperature(over, y)
    assert 2.3 < T < 3.9
    cal = apply_temperature(over, T)
    assert abs(cal.max(1).mean() - (cal.argmax(1) == y).mean()) < 0.03
    assert np.allclose(apply_temperature(over, 1.0), over)


def test_grasp_started_without_user_activation_is_charged_as_a_false_closure():
    import numpy as np
    from psa.baselines import AutonomyOnly, Oracle
    from psa.interface import Params
    from psa.policies import LevelPolicy
    from psa.task import run_trial, simulate_object
    K, W, onset, g = 8, 30, 3, 2
    P = np.full((W, K), 0.02); P[:, g] = 0.86
    act = np.where(np.arange(W) < onset, 0.03, 0.6)
    obj = simulate_object(np.random.default_rng(1), K, g, r=1.0)
    p = Params(belief=False)
    _, auto = run_trial(AutonomyOnly(p), 0, P, act, g, obj)
    _, orac = run_trial(Oracle(p), 0, P, act, g, obj)
    _, l0 = run_trial(LevelPolicy(0, p), 0, P, act, g, obj)
    assert auto["premature"] == 1 and auto["harm"] >= float(obj["harm"].max())
    assert orac["premature"] == 0 and orac["harm"] == 0 and orac["success"] == 1
    assert l0["premature"] == 0
    assert orac["utility"] >= l0["utility"]


def test_informative_confidence_changes_only_the_confidence():
    import numpy as np
    from psa.task import simulate_object
    a = simulate_object(np.random.default_rng(5), 8, 1, 0.8)
    b = simulate_object(np.random.default_rng(5), 8, 1, 0.8, conf_informative=True)
    assert a["ctx_right"] == b["ctx_right"] and a["fragile"] == b["fragile"] and a["slip"] == b["slip"]
    assert int(np.argmax(a["p_c"])) == int(np.argmax(b["p_c"]))
    lo, hi = (0.70, 0.95) if b["ctx_right"] else (0.55, 0.80)
    assert lo <= b["p_c"].max() <= hi
