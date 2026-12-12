"""Loading raw OSHA files.

Column names are normalised (lower case, underscores) but otherwise left as OSHA
publishes them. Exact field names are confirmed in Phase 3, not assumed here.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

READABLE = {".csv", ".xlsx", ".xls", ".zip"}
TABLE_SUFFIXES = {".csv", ".xlsx", ".xls"}


def normalise_column(name: str) -> str:
    """'Final Narrative' -> 'final_narrative', 'Primary NAICS' -> 'primary_naics'."""
    name = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip())
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)  # camelCase -> camel_case
    return re.sub(r"_+", "_", name).strip("_").lower()


def _read_csv_bytes(raw: bytes | Path) -> pd.DataFrame:
    """Read CSV from a path or bytes, trying common encodings."""
    last_err = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            src = io.BytesIO(raw) if isinstance(raw, bytes) else raw
            return pd.read_csv(src, encoding=enc, low_memory=False)
        except UnicodeDecodeError as err:
            last_err = err
    raise last_err  # type: ignore[misc]


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [normalise_column(c) for c in df.columns]
    return df


def read_table(path: Path) -> pd.DataFrame:
    """Read one CSV/Excel file."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return _finish(pd.read_excel(path))
    return _finish(_read_csv_bytes(path))


def read_zip(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Read every CSV/Excel file inside a .zip (no need to extract it first)."""
    out = []
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            suffix = Path(member).suffix.lower()
            if member.startswith("__MACOSX") or suffix not in TABLE_SUFFIXES:
                continue
            raw = zf.read(member)
            if suffix == ".csv":
                df = _read_csv_bytes(raw)
            else:
                df = pd.read_excel(io.BytesIO(raw))
            out.append((f"{Path(path).name}/{member}", _finish(df)))
    return out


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
        tables = read_zip(f) if f.suffix.lower() == ".zip" else [(f.name, read_table(f))]
        for name, df in tables:
            df["_source_file"] = name
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSV/Excel tables found in {folder} (including inside zips)")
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


DATE_FORMATS = ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y", "%d%b%Y", "%d%b%y", "%Y/%m/%d", "%Y%m%d",
                "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d%b%y:%H:%M:%S", "%d%b%Y:%H:%M:%S")


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates written in different formats across OSHA files.

    Each format is tried only on values still unparsed, so mixed files work.
    Values matching none of the formats stay NaT (count them, don't guess).
    """
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        todo = out.isna() & s.notna()
        if not todo.any():
            break
        out.loc[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out
