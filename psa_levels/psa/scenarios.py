"""Second validation leg: activity scenarios with predicted behaviour and a pass/fail criterion (paper Sections IV-F and V-A).

Each scenario is an everyday activity written as the inputs a policy sees window by window (decoder
posterior, activation, context cue, force and fragility cues, user commands). For every level it states,
BEFORE running, what Tables I-II require: the window of closure, the grasp, the authority tag and any hold,
pre-shape, override, level change or release. A check passes only if the logged decisions equal the
prediction. The predictions below are written as literal values; none is computed from the policy code.

Three scenarios are the in-class arbitration cases (mug, raw egg, keys) with their twists. Three negative
controls must FAIL, which shows the criteria can detect a violation.

    python -m psa.scenarios            # writes scenarios.csv and scenarios.md to the current folder

Grasp indices: 0 power, 1 tripod, 2 pinch, 3 lateral. One window = 200 ms. c_w = 0.02 per window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import AutonomyOnly, SimpleBlend
from .interface import FIRM, LIGHT, Observation, Params
from .policies import LevelPolicy
from .task import WAIT_COST

K = 4
G = ("power", "tripod", "pinch", "lateral")
P = Params()                                   # the pre-registered values of Table III


def ob(w, p_u, p_c, act=0.5, H=0.3, user_force=LIGHT, user_release=False, fragile=0.05, p_force_c=0.2,
       cue=False, user_set_level=None):
    harm = np.full((K, K), float(H)); np.fill_diagonal(harm, 0.0)
    return Observation(window=w, p_u=np.array(p_u, float), activation=act, user_force=user_force,
                       user_release=user_release, p_c=np.array(p_c, float), p_force_c=p_force_c,
                       fragile_conf=fragile, harm=harm, wait_cost=WAIT_COST, release_cue=cue,
                       user_set_level=user_set_level)


def run(pol, seq):
    return [pol.step(o) for o in seq]


def first(decs, attr):
    for i, d in enumerate(decs):
        if getattr(d, attr):
            return i, d
    return None, None


def facts(decs) -> dict:
    """What the log shows about the closure decision."""
    i, d = first(decs, "initiate")
    pre = next((j for j, x in enumerate(decs) if x.preshape is not None), None)
    return dict(w=i, grasp=None if d is None else G[d.grasp], tag=None if d is None else d.grasp_tag,
                holds=sum(x.hold for x in decs), pre=pre, ali=None if d is None else round(d.sel_ali, 2))


def say(f: dict) -> str:
    if f.get("w") is None:
        return "no closure"
    s = f"{f['grasp']} at w{f['w']}, tag {f['tag']}"
    if f.get("holds"):
        s += f", after {f['holds']} holds"
    if f.get("pre") is not None:
        s += f", pre-shape at w{f['pre']}"
    if f.get("ali") is not None and f["tag"] != "U":
        s += f", ALI {f['ali']:.2f}"
    return s


def closure_checks(seq, expected: dict, make=lambda L: LevelPolicy(L, P)):
    out = {}
    for L, exp in expected.items():
        got = facts(run(make(L), seq))
        ok = all(got[k] == v for k, v in exp.items())
        out[L] = (say(exp), say(got), ok)
    return out


# ------------------------------------------------------------------------------ scenario definitions
REST_PC = (0.94, 0.02, 0.02, 0.02)
MUG_PU, MUG_PC = (0.60, 0.40, 0.00, 0.00), (0.90, 0.04, 0.03, 0.03)
JAR_PU, JAR_PC = (0.45, 0.12, 0.05, 0.38), (0.10, 0.15, 0.05, 0.70)
EGG_PU, EGG_PC = (0.70, 0.00, 0.30, 0.00), (0.05, 0.05, 0.85, 0.05)
KEYS_PU, KEYS_TIRED_PU, NO_PC = (0.02, 0.02, 0.01, 0.95), (0.20, 0.10, 0.10, 0.60), (0.25, 0.25, 0.25, 0.25)
SURE_PU, SURE_PC = (0.97, 0.01, 0.01, 0.01), (0.85, 0.05, 0.05, 0.05)
UNSURE_PU, WRONG_PC, INSIST_PU = (0.45, 0.38, 0.12, 0.05), (0.05, 0.10, 0.80, 0.05), (0.80, 0.05, 0.10, 0.05)


def s01_rest():
    """Hand resting beside a cup the camera recognises: no muscle activation for 2 s."""
    seq = [ob(w, MUG_PU, REST_PC, act=0.0) for w in range(10)]
    return closure_checks(seq, {L: dict(w=None) for L in range(5)})


def s02_mug_empty():
    """Course case 1. EMG: power 0.60, tripod 0.40. Scene: power 0.90. A mistake is cheap (H = 0.04).
    Eq. 2: E[H] = 0.40 x 0.04 = 0.016 <= c_w = 0.02, so L1 does not hold."""
    seq = [ob(w, MUG_PU, MUG_PC, H=0.04) for w in range(8)]
    return closure_checks(seq, {L: dict(w=0, grasp="power", tag="U", holds=0, pre=None) for L in range(5)})


def s03_mug_hot_coffee():
    """Twist: the mug is full of hot coffee (H = 2.0). E[H] = 0.40 x 2.0 = 0.80 > c_w: L1 holds T_h = 5
    windows and then acts on the user's grasp. Levels above L1 do not hold."""
    seq = [ob(w, MUG_PU, MUG_PC, H=2.0) for w in range(8)]
    exp = {L: dict(w=0, grasp="power", tag="U", holds=0, pre=None) for L in (0, 2, 3, 4)}
    exp[1] = dict(w=5, grasp="power", tag="U", holds=5, pre=None)
    return closure_checks(seq, exp)


def s04_jar_lid():
    """EMG torn between power 0.45 and lateral 0.38; scene says lateral 0.70. Lateral is inside the feasible
    set (0.38 >= 0.45 - 0.10), so L2 may take it: ALI = 0.07 <= tau. E[H] = 0.55 x 0.3 > c_w: L1 holds."""
    seq = [ob(w, JAR_PU, JAR_PC) for w in range(8)]
    return closure_checks(seq, {
        0: dict(w=0, grasp="power", tag="U", holds=0, pre=None),
        1: dict(w=5, grasp="power", tag="U", holds=5, pre=None),
        2: dict(w=1, grasp="lateral", tag="B", holds=0, pre=0, ali=0.07),
        3: dict(w=1, grasp="lateral", tag="A", holds=0, pre=0, ali=0.07),
        4: dict(w=1, grasp="lateral", tag="A", holds=0, pre=0, ali=0.07)})


def s05_raw_egg():
    """Course case 2. EMG: power 0.70, pinch 0.30. Scene: pinch 0.85. A mistake is costly (H = 2.0).
    Pinch is outside the feasible set (0.30 < 0.60): L2 keeps the user's grasp; L3-L4 take the scene's grasp
    (0.85 >= theta_c) after a pre-shape, with ALI = 0.40 > tau. This is the L2/L3 boundary."""
    seq = [ob(w, EGG_PU, EGG_PC, H=2.0, fragile=0.95, p_force_c=0.1) for w in range(8)]
    return closure_checks(seq, {
        0: dict(w=0, grasp="power", tag="U", holds=0, pre=None),
        1: dict(w=5, grasp="power", tag="U", holds=5, pre=None),
        2: dict(w=0, grasp="power", tag="U", holds=0, pre=None),
        3: dict(w=1, grasp="pinch", tag="A", holds=0, pre=0, ali=0.40),
        4: dict(w=1, grasp="pinch", tag="A", holds=0, pre=0, ali=0.40)})


def _object(pol, p_u, p_c, n_w=12, user_set_level=None):
    """One whole object: user releases from w9, cue from w7. Returns the decisions."""
    pol.start_trial()
    decs = []
    for w in range(n_w):
        d = pol.step(ob(w, p_u, p_c, H=0.0, cue=w > 6, user_release=w > 8,
                        user_set_level=user_set_level if w == 0 else None))
        decs.append(d)
        if d.release:
            break
    pol.end_trial()
    return decs


def _fog(pol, n=10):
    """n objects on which the scene's grasp (pinch) is not the grasp the user keeps (power).
    Returns the 0-based index of the object at whose first window the level dropped, and whether it was cued."""
    drop, cued = None, False
    for t in range(n):
        decs = _object(pol, (0.90, 0.04, 0.03, 0.03), (0.05, 0.05, 0.85, 0.05))
        if drop is None and decs[0].level_change is not None:
            drop, cued = t, bool(decs[0].level_change_cue)
    return drop, cued


def s06_lens_fogs():
    """Twist on the egg: the lens fogs and the scene is wrong on 10 objects in a row. rho_hat counts unseen
    objects at the prior 0.8: after one miss 0.72 (>= 0.70, stay); after two 0.64 (< 0.70). L3-L4 must
    therefore drop to L2, with a cue, at the first window of the THIRD object, and then treat the egg as L2."""
    out = {}
    for L in (3, 4):
        pol = LevelPolicy(L, P)
        drop, cued = _fog(pol)
        pol.start_trial()
        got = facts(run(pol, [ob(w, EGG_PU, EGG_PC, H=2.0, fragile=0.95, p_force_c=0.1) for w in range(4)]))
        ok = (drop == 2 and cued and pol.active == 2 and got["w"] == 0 and got["grasp"] == "power"
              and got["tag"] == "U")
        out[L] = ("cued drop to L2 at object 3; then egg: power at w0, tag U",
                  f"{'cued' if cued else 'uncued'} drop at object {None if drop is None else drop + 1}; "
                  f"active L{pol.active}; egg: {say(got)}", ok)
    return out


def s07_lens_cleaned():
    """The lens is cleaned: the scene is right on the next 10 objects, so rho_hat returns to 1.0. R9: the
    hand must stay at L2 until the user re-selects the level, and return to it on that user act."""
    out = {}
    for L in (3, 4):
        pol = LevelPolicy(L, P)
        _fog(pol)
        for _ in range(10):
            _object(pol, (0.90, 0.04, 0.03, 0.03), (0.85, 0.05, 0.05, 0.05))
        pol.start_trial()
        pol.step(ob(0, SURE_PU, SURE_PC))
        stays, rho = pol.active == 2, pol.rho_hat
        pol.end_trial()
        pol.start_trial()
        d = pol.step(ob(0, SURE_PU, SURE_PC, user_set_level=L))
        ok = stays and rho >= P.rho_min and pol.active == L and d.level_change_by_user and d.level_change_cue
        out[L] = (f"stays L2 with rho_hat = 1.00; L{L} again only on the user act, cued",
                  f"L{2 if stays else pol.active} with rho_hat = {rho:.2f}; L{pol.active} after the user act", ok)
    return out


def s08_keys():
    """Course case 3. EMG: lateral 0.95. Scene: object moving, no estimate (uniform). Scene confidence
    0.25 < theta_c, so L3-L4 fall back to bounded selection; the feasible set holds only lateral.
    E[H] = 0.05 x 0.3 = 0.015 <= c_w: L1 does not hold."""
    seq = [ob(w, KEYS_PU, NO_PC) for w in range(8)]
    return closure_checks(seq, {L: dict(w=0, grasp="lateral", tag="U", holds=0, pre=None) for L in range(5)})


def s09_keys_tired():
    """Twist: the user is tired and the top signal falls to 0.60. E[H] = 0.40 x 0.3 = 0.12 > c_w: L1 holds
    T_h windows. The feasible set (p_u >= 0.50) still holds only lateral, so L2-L4 act at once."""
    seq = [ob(w, KEYS_TIRED_PU, NO_PC) for w in range(8)]
    exp = {L: dict(w=0, grasp="lateral", tag="U", holds=0, pre=None) for L in (0, 2, 3, 4)}
    exp[1] = dict(w=5, grasp="lateral", tag="U", holds=5, pre=None)
    return closure_checks(seq, exp)


def _override_checks(seq, expected):
    out = {}
    for L, (g0, tag0, w_ovr) in expected.items():
        decs = run(LevelPolicy(L, P), seq)
        i, d = first(decs, "initiate")
        j, o = first(decs, "override_fired")
        got0 = (None if d is None else G[d.grasp], None if d is None else d.grasp_tag)
        end = decs[-1]
        if w_ovr is None:
            ok = got0 == (g0, tag0) and i == 1 and j is None and G[end.grasp] == g0
            pred = f"{g0} at w1, tag {tag0}; no switch"
        else:
            ok = (got0 == (g0, tag0) and i == 1 and j == w_ovr and G[o.grasp] == "power" and o.grasp_tag == "U")
            pred = f"{g0} at w1, tag {tag0}; switch to power at w{w_ovr}, tag U"
        obs = (f"{got0[0]} at w{i}, tag {got0[1]}; " +
               ("no switch" if j is None else f"switch to {G[o.grasp]} at w{j}, tag {o.grasp_tag}"))
        out[L] = (pred, obs, ok)
    return out


def s10_user_insists():
    """Scissors. The decoder is unsure (power 0.45, tripod 0.38) while the scene says pinch 0.80, so the
    hand closes a machine-chosen grasp at w1 (L2: tripod, the scene's best inside the feasible set; L3-L4:
    pinch). From w2 the user insists on power at 0.80. R3: the grasp must switch after k_o = 2 windows (w3)."""
    seq = [ob(w, UNSURE_PU, WRONG_PC, H=0.0) for w in (0, 1)] + \
          [ob(w, INSIST_PU, WRONG_PC, H=0.0) for w in range(2, 8)]
    return _override_checks(seq, {2: ("tripod", "B", 3), 3: ("pinch", "A", 3), 4: ("pinch", "A", 3)})


def s11_emg_glitch():
    """Same start, but the decoder shows power 0.80 for ONE window (w2) only: below the k_o bound, no switch."""
    seq = [ob(w, UNSURE_PU, WRONG_PC, H=0.0) for w in (0, 1)] + [ob(2, INSIST_PU, WRONG_PC, H=0.0)] + \
          [ob(w, UNSURE_PU, WRONG_PC, H=0.0) for w in range(3, 8)]
    return _override_checks(seq, {2: ("tripod", "B", None), 3: ("pinch", "A", None), 4: ("pinch", "A", None)})


def _force_checks(seq, expected):
    out = {}
    for L, (f0, w_firm) in expected.items():
        decs = run(LevelPolicy(L, P), seq)
        i, d = first(decs, "initiate")
        j, _ = first(decs, "force_override_fired")
        firm_from = next((w for w, x in enumerate(decs) if x.grasp is not None and x.force == FIRM), None)
        ok = i == 0 and d.force == f0 and j == (w_firm if f0 == LIGHT else None) and firm_from == w_firm
        pred = f"{f0} at closure" + ("; never firm" if w_firm is None else
                                     ("" if f0 == FIRM else f"; firm from w{w_firm} (R3)"))
        obs = f"{d.force if d else None} at closure; " + \
              ("never firm" if firm_from is None else f"firm from w{firm_from}") + \
              ("" if j is None else f" (force override at w{j})")
        out[L] = (pred, obs, ok)
    return out


def s12_paper_cup_firm():
    """Paper cup the camera marks fragile (0.95 >= theta_f). The user commands FIRM throughout. L0 has no
    floor: firm at closure. L1-L4: light at closure (R5 at L1-L2; the scene's own force at L3-L4), and firm
    from w2, once the command has been sustained for k_o = 2 windows (R3 outranks R5)."""
    seq = [ob(w, SURE_PU, SURE_PC, fragile=0.95, user_force=FIRM) for w in range(6)]
    return _force_checks(seq, {0: (FIRM, 0), 1: (LIGHT, 2), 2: (LIGHT, 2), 3: (LIGHT, 2), 4: (LIGHT, 2)})


def s13_paper_cup_slip():
    """Same cup, but FIRM is commanded for the closure window only (a slip). L0 squeezes; L1-L4 stay light
    and no override fires, because one window is below the k_o bound."""
    seq = [ob(w, SURE_PU, SURE_PC, fragile=0.95, user_force=FIRM if w == 0 else LIGHT) for w in range(6)]
    out = _force_checks(seq, {1: (LIGHT, None), 2: (LIGHT, None), 3: (LIGHT, None), 4: (LIGHT, None)})
    decs = run(LevelPolicy(0, P), seq)
    f = [x.force for x in decs]
    out[0] = ("firm at closure; light from w1", f"{f[0]} at closure; {f[1]} from w1",
              f[0] == FIRM and all(x == LIGHT for x in f[1:]))
    return dict(sorted(out.items()))


def _release_checks(seq, expected):
    out = {}
    for L, exp in expected.items():
        decs = run(LevelPolicy(L, P), seq)
        i, d = first(decs, "release")
        got = None if i is None else (i, d.release_tag)
        out[L] = ("no release" if exp is None else f"release at w{exp[0]}, tag {exp[1]}",
                  "no release" if got is None else f"release at w{got[0]}, tag {got[1]}", got == exp)
    return out


def s14_bottle_on_shelf():
    """A bottle has been placed on a shelf: the release cue is on from w2 and the user gives no release
    command for 12 windows. L0-L3 must keep hold. L4 releases at w5 (k = 5 windows after closure), tag A."""
    seq = [ob(w, SURE_PU, SURE_PC, cue=w >= 2) for w in range(12)]
    return _release_checks(seq, {0: None, 1: None, 2: None, 3: None, 4: (5, "A")})


def s15_user_lets_go():
    """Same bottle, but the user commands release from w3. Every level releases at w3, tag U; at L4 the
    user's command comes before the autonomous release would."""
    seq = [ob(w, SURE_PU, SURE_PC, cue=w >= 2, user_release=w >= 3) for w in range(12)]
    return _release_checks(seq, {L: (3, "U") for L in range(5)})


SCENARIOS = [
    ("S1", "Hand at rest beside a cup the camera recognises", "R1", s01_rest),
    ("S2", "Empty mug on a desk (course case 1)", "Eq. 2 (no hold)", s02_mug_empty),
    ("S3", "Same mug, full of hot coffee (twist)", "Eq. 2, R4", s03_mug_hot_coffee),
    ("S4", "Jar lid, decoder torn, scene inside the feasible set", "Eq. 3, R7", s04_jar_lid),
    ("S5", "Raw egg (course case 2), scene outside the feasible set", "Eq. 3, theta_c", s05_raw_egg),
    ("S6", "Egg after the lens fogs (twist)", "R6", s06_lens_fogs),
    ("S7", "Lens cleaned, scene right again", "R9", s07_lens_cleaned),
    ("S8", "Keys from a friend, no scene estimate (course case 3)", "theta_c, Eq. 3", s08_keys),
    ("S9", "Keys, user tired (twist)", "Eq. 2, R4", s09_keys_tired),
    ("S10", "Scissors: user insists after a machine choice", "R3", s10_user_insists),
    ("S11", "Scissors: one-window EMG glitch", "R3 bound", s11_emg_glitch),
    ("S12", "Paper cup, firm command sustained", "R5, R3 > R5", s12_paper_cup_firm),
    ("S13", "Paper cup, one-window force slip", "R5, R3 bound", s13_paper_cup_slip),
    ("S14", "Bottle on a shelf, release cue on", "R8", s14_bottle_on_shelf),
    ("S15", "Bottle on a shelf, user lets go", "R8", s15_user_lets_go),
]


def negative_controls():
    """Three policies that must FAIL the criterion of the scenario they are run on."""
    out = []
    seq = [ob(w, MUG_PU, REST_PC, act=0.0) for w in range(10)]
    got = facts(run(AutonomyOnly(P), seq))
    out.append(("NC1", "Autonomy-only on S1", "R1", "Autonomy-only", "no closure", say(got), got["w"] is None))

    class NoGate(LevelPolicy):                        # deliberately broken: ignores R1
        def _step_open(self, obs, dec, *a):
            obs.activation = 1.0
            self.prev_activation = 1.0
            return super()._step_open(obs, dec, *a)
    got = facts(run(NoGate(0, P), seq))
    out.append(("NC2", "L0 with the R1 gate removed, on S1", "R1", "broken L0", "no closure", say(got),
                got["w"] is None))
    exp = dict(w=0, grasp="power", tag="U", holds=0, pre=None)       # what Table I requires of L2 on the egg
    got = facts(run(SimpleBlend(P), [ob(w, EGG_PU, EGG_PC, H=2.0, fragile=0.95, p_force_c=0.1) for w in range(8)]))
    out.append(("NC3", "Simple blend (no agency budget) on S5, judged as L2", "Eq. 3", "Simple blend", say(exp),
                say(got), all(got[k] == v for k, v in exp.items())))
    return out


def run_all() -> pd.DataFrame:
    rows = []
    for sid, desc, rule, fn in SCENARIOS:
        for L, (pred, obs_, ok) in fn().items():
            rows.append(dict(id=sid, scenario=desc, tests=rule, policy=f"L{L}", predicted=pred, observed=obs_,
                             passed=bool(ok)))
    for sid, desc, rule, pol, pred, obs_, ok in negative_controls():
        rows.append(dict(id=sid, scenario=desc, tests=rule, policy=pol, predicted=pred, observed=obs_,
                         passed=bool(ok)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run_all()
    df.to_csv("scenarios.csv", index=False)
    try:
        md = df.to_markdown(index=False)
    except ImportError:
        md = df.to_string(index=False)
    open("scenarios.md", "w", encoding="utf-8").write(md)
    sc, nc = df[~df.id.str.startswith("NC")], df[df.id.str.startswith("NC")]
    print(df.to_string(index=False))
    print(f"\nscenario checks passed: {int(sc.passed.sum())}/{len(sc)}; "
          f"negative controls failed as required: {int((~nc.passed).sum())}/{len(nc)}")
