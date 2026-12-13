"""Data-derived risk matrix helpers (objective O5): rates, shrinkage, bootstrap, level binning."""
from __future__ import annotations

import numpy as np
import pandas as pd

PER_HOURS = 200_000  # OSHA convention: 100 full-time workers x 2,000 h


def gamma_poisson_shrink(cases: np.ndarray, hours: np.ndarray, min_var_frac: float = 0.01) -> tuple[np.ndarray, dict]:
    """Empirical-Bayes rates (per hour) for groups that share one event type.

    Prior Gamma(alpha, beta) fitted by method of moments on the groups' raw rates; posterior mean
    (cases + alpha) / (hours + beta). Small groups move towards the pooled rate, large ones barely move.
    """
    cases, hours = np.asarray(cases, float), np.asarray(hours, float)
    m = cases.sum() / hours.sum()
    if m == 0:
        return np.zeros_like(cases), {"pooled_rate": 0.0, "alpha": 0.0, "beta": 0.0}
    raw = cases / hours
    w = hours / hours.sum()
    between = float(np.sum(w * (raw - m) ** 2) - m * np.mean(1 / hours))  # observed minus Poisson noise
    v = max(between, min_var_frac * m ** 2)
    alpha, beta = m ** 2 / v, m / v
    return (cases + alpha) / (hours + beta), {"pooled_rate": m, "alpha": alpha, "beta": beta}


def credibility_mean(total: np.ndarray, n: np.ndarray, prior_mean: float, k: float = 30.0) -> np.ndarray:
    """Shrink a per-case mean towards prior_mean as if k extra cases at the prior had been observed."""
    total, n = np.asarray(total, float), np.asarray(n, float)
    return (total + k * prior_mean) / (n + k)


def poisson_bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_boot: int = 200, seed: int = 0,
                            chunk: int = 50) -> tuple[float, float]:
    """95% CI for sum(num)/sum(den) resampling units (establishments) with Poisson(1) weights."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, n_boot, chunk):
        w = rng.poisson(1.0, size=(min(chunk, n_boot - start), len(num)))
        d = w @ den
        vals.append(np.where(d > 0, (w @ num) / np.where(d > 0, d, 1), np.nan))
    vals = np.concatenate(vals)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def levels(values: pd.Series, n_levels: int = 5) -> pd.Series:
    """1..n_levels by quantiles of log(values) across cells (data-derived, not a standard's scale)."""
    v = np.log(values.clip(lower=1e-12))
    edges = np.quantile(v, np.linspace(0, 1, n_levels + 1)[1:-1])
    return pd.Series(np.searchsorted(edges, v, side="right") + 1, index=values.index)
