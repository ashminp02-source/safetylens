"""Compare report JSONs with the headline numbers recorded in docs/expected_results.json."""
from __future__ import annotations

import json
from pathlib import Path


def run_checks(expected_file: Path, reports_dir: Path) -> list[dict]:
    spec = json.loads(Path(expected_file).read_text())
    out = []
    for c in spec["checks"]:
        row = {**c, "found": None, "status": "missing"}
        p = Path(reports_dir) / c["file"]
        if p.exists():
            v = json.loads(p.read_text())
            try:
                for k in c["keys"]:
                    v = v[k]
                row["found"] = v
                row["status"] = "ok" if abs(float(v) - c["value"]) <= c["tol"] + 1e-9 else "DIFFERENT"
            except (KeyError, IndexError, TypeError):
                row["status"] = "key missing"
        out.append(row)
    return out
