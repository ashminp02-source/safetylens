import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safetylens.io import load_source, normalise_column, profile  # noqa: E402


def test_normalise_column():
    assert normalise_column("Final Narrative") == "final_narrative"
    assert normalise_column("Primary NAICS") == "primary_naics"
    assert normalise_column("EventTitle") == "event_title"


def test_load_and_profile(tmp_path):
    (tmp_path / "a.csv").write_text("ID,Final Narrative\n1,Worker caught in conveyor\n2,\n")
    df = load_source(tmp_path)
    assert list(df.columns) == ["id", "final_narrative", "_source_file"]
    prof = profile(df).set_index("column")
    assert prof.loc["final_narrative", "pct_missing"] == 50.0


def test_reads_csv_inside_zip(tmp_path):
    import zipfile
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        zf.writestr("inner/cases.csv", "Case Number,Incident Description\n7,Hand caught in press\n")
    df = load_source(tmp_path)
    assert df.loc[0, "incident_description"] == "Hand caught in press"
    assert df.loc[0, "_source_file"] == "data.zip/inner/cases.csv"
