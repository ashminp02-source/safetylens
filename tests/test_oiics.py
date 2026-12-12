import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safetylens.oiics import sector_of, truncate  # noqa: E402


def test_truncate_levels():
    s = pd.Series([1214, 42.0, 4, None])
    assert truncate(s, 1).tolist()[:3] == ["1", "4", "4"]
    two = truncate(s, 2)
    assert two.iloc[0] == "12" and two.iloc[1] == "42" and pd.isna(two.iloc[2])


def test_sector_of():
    s = pd.Series(["327310", 331110, "493110", "236220", "111110"])
    assert sector_of(s).tolist() == ["Cement & concrete products", "Primary metals (incl. steel)",
                                     "Warehousing & storage", "Construction", "Other"]
