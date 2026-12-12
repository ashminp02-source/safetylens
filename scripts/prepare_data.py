"""Phase 6 step 1: build the cleaned, labelled, time-split SIR dataset.

Usage: python scripts/prepare_data.py
Reads  data/processed/sir.parquet (from inspect_data.py)
Writes data/processed/sir_clean.parquet and reports/prepare_log.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from safetylens.data_prep import prepare_sir  # noqa: E402
from safetylens.paths import DATA_PROCESSED, REPORTS  # noqa: E402

sir = pd.read_parquet(DATA_PROCESSED / "sir.parquet")
clean, log = prepare_sir(sir)
clean.to_parquet(DATA_PROCESSED / "sir_clean.parquet", index=False)
REPORTS.mkdir(exist_ok=True)
(REPORTS / "prepare_log.json").write_text(json.dumps(log, indent=2))

for k, v in log.items():
    print(f"{k:<32}{v:>10,}")
print("\nLabel distribution by split (% of split):")
print((pd.crosstab(clean["label_name"], clean["split"], normalize="columns") * 100).round(1).to_string())
print("\nSaved: data/processed/sir_clean.parquet, reports/prepare_log.json")
