import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safetylens.risk import credibility_mean, gamma_poisson_shrink, levels, poisson_bootstrap_ratio  # noqa: E402


def test_shrinkage_moves_small_groups_more():
    cases = np.array([2, 1000, 0])
    hours = np.array([1e4, 1e7, 1e4])
    post, prior = gamma_poisson_shrink(cases, hours)
    raw = cases / hours
    assert abs(post[1] - raw[1]) / raw[1] < 0.01          # big group barely moves
    assert post[2] > 0                                    # zero-case group pulled up
    assert abs(post[0] - prior["pooled_rate"]) < abs(raw[0] - prior["pooled_rate"])


def test_credibility_mean():
    assert credibility_mean(np.array([0.0]), np.array([0]), 10.0)[0] == 10.0
    assert abs(credibility_mean(np.array([3000.0]), np.array([1000]), 10.0)[0] - 3.2) < 0.01


def test_bootstrap_contains_point_and_levels():
    rng = np.random.default_rng(0)
    den = rng.uniform(1e4, 1e5, 500)
    num = rng.poisson(den * 1e-4)
    lo, hi = poisson_bootstrap_ratio(num, den, n_boot=200)
    assert lo < num.sum() / den.sum() < hi
    lv = levels(pd.Series([1, 10, 100, 1000, 10000.0]))
    assert list(lv) == [1, 2, 3, 4, 5]
