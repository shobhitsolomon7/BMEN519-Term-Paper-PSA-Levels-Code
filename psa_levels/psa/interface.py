"""Data types exchanged between the harness (through the adapter) and the level policies.

One `Observation` arrives every decision window (200 ms in harness v1.0). The policy returns one
`Decision`. Every field the rule checker needs is written to the window log by `Decision.to_log()`.

ADAPTER NOTE: `adapter.py` is the only place that translates between a data source (Ninapro replay, the
mock decoder, or the course harness) and these classes.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

# Authority tags (Table I)
U, A, B = "U", "A", "B"
LIGHT, FIRM = "light", "firm"


@dataclass
class Observation:
    """What the policy sees in one window."""
    window: int                     # index of the window within the trial (0, 1, 2, ...)
    p_u: np.ndarray                 # decoder intent posterior over K grasps (sums to 1)
    activation: float               # decoder activation level (muscle effort), 0..1
    user_force: str                 # force the user is commanding: LIGHT or FIRM
    user_release: bool              # user is commanding release in this window
    p_c: np.ndarray                 # context prior over K grasps (simulated object recognition)
    p_force_c: float                # context's probability that the object needs FIRM force
    fragile_conf: float             # context's confidence that the object is fragile, 0..1
    harm: np.ndarray                # K x K harm matrix H[g_exec, g_true] for this object (0 on diagonal)
    wait_cost: float                # c_w: harness time cost of one window
    release_cue: bool               # task cue saying the object may be released now
    elapsed_s: float = 0.0          # elapsed time in the trial
    user_set_level: Optional[int] = None  # a user act that (re)sets the level, if any this window
    # ground truth: ONLY the oracle baseline may read these; level policies never do
    true_grasp: Optional[int] = None
    true_force: Optional[str] = None

    @property
    def K(self) -> int:
        return len(self.p_u)


@dataclass
class Decision:
    """What the policy does in one window, with authority tags and logged events."""
    level_configured: int
    level_active: int
    initiate: bool = False          # a grasp closure STARTS in this window
    initiate_tag: Optional[str] = None
    grasp: Optional[int] = None     # grasp currently executed / being closed (None = open)
    grasp_tag: Optional[str] = None
    force: Optional[str] = None
    force_tag: Optional[str] = None
    release: bool = False
    release_tag: Optional[str] = None
    hold: bool = False              # R4 hold in this window
    preshape: Optional[int] = None  # R7 cue: grasp shown by pre-shaping before closure
    override_fired: bool = False    # R3 switch executed in this window
    force_override_fired: bool = False
    level_change: Optional[int] = None   # new active level, if it changed this window
    level_change_cue: bool = False
    level_change_by_user: bool = False
    # diagnostics written to the log
    g_u: int = -1
    c_u: float = float("nan")
    g_c: int = -1
    c_c: float = float("nan")
    ali: float = float("nan")       # ALI of the executed grasp in this window: max(0, c_u - p_u(g))
    sel_g_u: int = -1               # at closure: the user's top grasp in the window the grasp was SELECTED
    sel_ali: float = float("nan")   # at closure: ALI of the selected grasp in the window it was selected
    exp_harm_gu: float = float("nan")  # Eq. 1 for the user's top grasp, under the decoder posterior
    rho_hat: float = float("nan")
    p_used_top: float = float("nan")  # decoder confidence c_u (for the calibration check)
    g_used_top: int = -1
    activation: float = float("nan")
    activation_prev: float = float("nan")

    def to_log(self) -> dict:
        return asdict(self)


@dataclass
class Params:
    """Policy parameters (Table III). theta_a, beta and eps are tuned (on development participants); the others
    are policy values fixed a priori. All are written to params_frozen.json before any held-out run."""
    theta_a: float = 0.20        # R1 activation threshold (tuned on {0.10, 0.20, 0.30})
    tau: float = 0.10            # L2 agency budget (Zhang et al. 2026)
    theta_o: float = 0.60        # R3 override confidence = (1 + tau_max)/2 with tau_max = 0.20
    k_o: int = 2                 # R3 override duration (windows): shortest run one stray window cannot trigger
    T_h: int = 5                 # R4 maximum hold (windows) = 1 s
    rho_min: float = 0.70        # R6 reliability threshold
    N_rho: int = 10              # R6 memory (objects)
    theta_c: float = 0.60        # L3 context confidence needed to take selection
    theta_f: float = 0.80        # R5 fragile confidence
    k_release: int = 5           # L4 windows after closure before an autonomous release = k_o + HOLD_K
    rho_prior: float = 0.80      # value at which not-yet-seen objects count in rho_hat
    # goal belief across windows (Section IV-B; course Chapter 10). beta and eps are chosen on development
    # participants (lowest calibration error); belief=False gives the single-window ablation.
    belief: bool = True
    beta: float = 0.5            # evidence tempering (neighbouring windows are not independent)
    eps: float = 0.05            # goal-transition leak toward uniform per window
    b_floor: float = 0.01        # floor under the belief before renormalizing

    def to_dict(self) -> dict:
        return asdict(self)
