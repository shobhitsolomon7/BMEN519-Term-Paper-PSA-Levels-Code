"""Statistics (paper Section IV-E): participant-level bootstrap CIs, Wilcoxon signed-rank tests,
Holm correction across the H1-H6 family, Cohen's d_z, and Cohen's kappa for the classification line."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st


def bootstrap_ci(x, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0):
    """Percentile CI of the mean, resampling participants with replacement."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def dz(diff) -> float:
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    return float(d.mean() / sd) if sd and sd > 0 else np.nan


def paired_test(a, b, alternative: str = "greater", n_boot: int = 10_000, seed: int = 0) -> dict:
    """a, b: per-participant values in the SAME participant order. Tests a > b by default."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    try:
        p = st.wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p = np.nan
    return dict(n=int(m.sum()), mean_diff=float(d.mean()) if len(d) else np.nan, ci_lo=lo, ci_hi=hi,
                p=float(p), dz=dz(d))


def one_sample_test(x, alternative: str = "greater", n_boot: int = 10_000, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    lo, hi = bootstrap_ci(x, n_boot=n_boot, seed=seed)
    try:
        p = st.wilcoxon(x, alternative=alternative).pvalue if np.any(x != 0) else 1.0
    except ValueError:
        p = np.nan
    return dict(n=len(x), mean_diff=float(x.mean()) if len(x) else np.nan, ci_lo=lo, ci_hi=hi, p=float(p), dz=dz(x))


def holm(pvals: dict, alpha: float = 0.05, m: int | None = None) -> dict:
    """Holm step-down: sort p ascending, compare k-th smallest with alpha/(m - k + 1), stop at first failure.
    `m` is the size of the registered family; a hypothesis not yet tested still counts towards it."""
    items = sorted(((k, v) for k, v in pvals.items() if not np.isnan(v)), key=lambda kv: kv[1])
    m = max(m or 0, len(items))
    out, still = {}, True
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        still = still and p < thr
        out[k] = dict(p=p, threshold=thr, reject=still)
    for k, v in pvals.items():
        out.setdefault(k, dict(p=v, threshold=np.nan, reject=False))
    return out


def cohen_kappa(coder1, coder2) -> float:
    """kappa = (p_o - p_e) / (1 - p_e)."""
    c1, c2 = pd.Series(coder1, dtype=str), pd.Series(coder2, dtype=str)
    p_o = float((c1.values == c2.values).mean())
    cats = sorted(set(c1) | set(c2))
    p_e = float(sum((c1 == c).mean() * (c2 == c).mean() for c in cats))
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else np.nan
