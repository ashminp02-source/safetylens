"""Loading raw OSHA files.

Column names are normalised (lower case, underscores) but otherwise left as OSHA
publishes them. Exact field names are confirmed in Phase 3, not assumed here.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

READABLE = {".csv", ".xlsx", ".xls"}


def normalise_column(name: str) -> str:
    """'Final Narrative' -> 'final_narrative', 'Primary NAICS' -> 'primary_naics'."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)  # camelCase -> camel_case
    return re.sub(r"_+", "_", name).strip("_").lower()


def read_table(path: Path) -> pd.DataFrame:
    """Read one CSV/Excel file, trying common encodings for CSVs."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        last_err = None
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(path, encoding=enc, low_memory=False)
                break
            except UnicodeDecodeError as err:
                last_err = err
        else:
            raise last_err  # type: ignore[misc]
    df.columns = [normalise_column(c) for c in df.columns]
    return df


def list_files(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in READABLE)


def load_source(folder: Path) -> pd.DataFrame:
    """Concatenate every readable file in a folder, tagging each row's source file."""
    files = list_files(folder)
    if not files:
        raise FileNotFoundError(f"No CSV/Excel files found in {folder}")
    frames = []
    for f in files:
        df = read_table(f)
        df["_source_file"] = f.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True, sort=False)


def profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, % missing, number of unique values, an example."""
    rows = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "pct_missing": round(100 * s.isna().mean(), 1),
            "n_unique": int(s.nunique(dropna=True)),
            "example": str(non_null.iloc[0])[:60] if len(non_null) else "",
        })
    return pd.DataFrame(rows)
