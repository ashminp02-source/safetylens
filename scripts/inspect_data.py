"""Phase 3 check: load each downloaded OSHA source and print a profile.

Usage:  python scripts/inspect_data.py
Reads CSV, Excel and .zip files (no need to extract). Writes a profile CSV per source to reports/ and caches a Parquet copy in data/processed/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from safetylens.io import load_source, profile  # noqa: E402
from safetylens.paths import DATA_PROCESSED, REPORTS, SOURCES  # noqa: E402

pd.set_option("display.width", 160, "display.max_rows", 200, "display.max_colwidth", 60)

for name, folder in SOURCES.items():
    print("=" * 80)
    print(f"{name}  ({folder})")
    print("  loading... (large files can take a minute)", flush=True)
    try:
        df = load_source(folder)
    except FileNotFoundError as err:
        print(f"  not found: {err}")
        continue
    print(f"  rows: {len(df):,}   columns: {df.shape[1]}   files: {df['_source_file'].nunique()}")
    prof = profile(df)
    print(prof.to_string(index=False))
    REPORTS.mkdir(exist_ok=True)
    prof.to_csv(REPORTS / f"profile_{name}.csv", index=False)
    DATA_PROCESSED.mkdir(exist_ok=True)
    df.astype({c: "string" for c in df.columns if df[c].dtype == object}).to_parquet(
        DATA_PROCESSED / f"{name}.parquet", index=False
    )
    print(f"  saved: reports/profile_{name}.csv, data/processed/{name}.parquet")
