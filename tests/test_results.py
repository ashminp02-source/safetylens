"""The committed reports must match the headline numbers quoted in the phase log / README."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safetylens.results_check import run_checks  # noqa: E402


def test_committed_reports_match_expected():
    rows = run_checks(ROOT / "docs" / "expected_results.json", ROOT / "reports")
    present = [r for r in rows if r["status"] != "missing"]
    if not present:
        pytest.skip("no reports present")
    bad = [f"{r['what']}: expected {r['value']} ± {r['tol']}, found {r['found']} ({r['status']})"
           for r in present if r["status"] != "ok"]
    assert not bad, "\n".join(bad)
