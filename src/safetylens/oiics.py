"""OIICS (Occupational Injury and Illness Classification System) helpers.

OIICS codes are hierarchical: each extra digit is a finer level, e.g. event
"4" Falls, slips, trips -> "42" Falls to lower level -> "421"... In the SIR file
codes are stored as integers, so the hierarchy level = number of digits.

Caveat: SOURCE division 0 (chemicals) codes start with "0"; stored as integers
they lose that zero, so source codes are ambiguous. EVENT, NATURE and PART OF
BODY divisions start at 1, so they are safe to truncate.
"""
from __future__ import annotations

import pandas as pd

# OIICS event/exposure divisions (first digit).
EVENT_DIVISIONS = {
    "1": "Violence and other injuries by persons or animals",
    "2": "Transportation incidents",
    "3": "Fires and explosions",
    "4": "Falls, slips, trips",
    "5": "Exposure to harmful substances or environments",
    "6": "Contact with objects and equipment",
    "7": "Overexertion and bodily reaction",
    "9": "Nonclassifiable",
}

# Sectors relevant to the project, by NAICS code prefix.
TARGET_SECTORS = {
    "Cement & concrete products": ("3273",),
    "Primary metals (incl. steel)": ("331",),
    "Fabricated metal products": ("332",),
    "Motor vehicles & parts": ("3361", "3362", "3363"),
    "Chemical manufacturing": ("325",),
    "Warehousing & storage": ("4931",),
    "Construction": ("23",),
}


def code_str(series: pd.Series) -> pd.Series:
    """Integer/float codes -> clean digit strings ('1214.0' -> '1214'); missing stays <NA>."""
    s = pd.to_numeric(series, errors="coerce").astype("Int64").astype("string")
    return s


def truncate(codes: pd.Series, level: int) -> pd.Series:
    """Hierarchy level: 1 = division, 2 = major group. Codes shorter than `level` -> <NA>."""
    s = code_str(codes)
    return s.where(s.str.len() >= level).str[:level]


def sector_of(naics: pd.Series) -> pd.Series:
    """Map NAICS codes to the project's target sectors ('Other' otherwise)."""
    s = code_str(naics).fillna("")
    out = pd.Series("Other", index=s.index, dtype="string")
    for name, prefixes in TARGET_SECTORS.items():
        out = out.mask(s.str.startswith(prefixes) & (out == "Other"), name)
    return out
