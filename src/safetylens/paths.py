"""Project paths, resolved relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SOURCES = {
    "sir": DATA_RAW / "sir",
    "ita_summary": DATA_RAW / "ita_summary",
    "ita_case": DATA_RAW / "ita_case",
}
