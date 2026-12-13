import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safetylens.data_prep import prepare_sir  # noqa: E402
from safetylens.evaluate import expected_calibration_error, macro_f1  # noqa: E402


def _sir():
    return pd.DataFrame({
        "upa": [1, 2, 3, 4, 5, 6],
        "event_date": ["1/1/2020", "1/1/2023", "1/1/2024", "1/1/2025", "1/1/2021", "1/1/2024"],
        "final_narrative": ["Worker fell from ladder.", "Hand caught in press", "Struck by forklift",
                            "worker  FELL from ladder", "Nonclassifiable text", ""],
        "event": [4221, 6411, 2423, 4221, 9999, 6411],
        "primary_naics": ["236220", "332710", "493110", "236220", "111", "332710"],
        "hospitalized": [1, 1, 1, 1, 1, 1], "amputation": [0, 1, 0, 0, 0, 1],
    })


def test_prepare_split_and_exclusions():
    clean, log = prepare_sir(_sir())
    assert log["excluded_nonclassifiable_event"] == 1
    assert log["excluded_empty_narrative"] == 1
    split = dict(zip(clean["upa"], clean["split"]))
    assert split[1] == "train" and split[2] == "val" and split[3] == "test"
    assert split[4] == "train"  # duplicate narrative of a 2020 record stays with it


def test_metrics():
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0
    proba = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert expected_calibration_error(["a", "b"], proba, ["a", "b"]) < 0.2


def test_harmonised_animal_label():
    sir = _sir()
    sir.loc[0, "event"] = 1311
    sir.loc[0, "final_narrative"] = "Employee was bitten by a dog."
    clean, log = prepare_sir(sir)
    row = clean[clean["upa"] == 1].iloc[0]
    assert row["label"] == "1" and row["label_h"] == "6" and row["animal_text"]
    assert log["harmonised_animal_codes"] == 1


def test_prepare_ita_reference_and_exclusions():
    from safetylens.data_prep import prepare_ita
    ita = pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "establishment_id": [1, 1, 1, 2, 2, 2],
        "case_number": ["a", "b", "b", "c", "d", "e"],
        "date_of_incident": ["01/12/2023", "16JAN2024", "16JAN2024", "02/02/2023", "02/03/2023", "02/04/2023"],
        "naics_code": [236220, 325100, 325100, 493110, 493110, 331110],
        "new_nar_what_happened": ["Worker fell from ladder", "Dog bit the employee on leg",
                                  "Dog bit the employee on leg", "", "Unknown event happened here", "Lifted heavy box"],
        "new_nar_before_incident": ["climbing", None, None, "x", "y", "z"],
        "new_nar_object_substance": ["ladder", "dog", "dog", "", "", "box"],
        "event_code_pred": [42.0, 13.0, 13.0, 64.0, 99.0, None],
    })
    df, log = prepare_ita(ita)
    assert log["excluded_empty_narrative"] == 1
    assert log["excluded_duplicate_case"] == 1
    assert log["excluded_nonclassifiable_event"] == 1
    assert log["excluded_no_predicted_event"] == 1
    assert list(df["ref_h"]) == ["4", "6"] and list(df["ref_div"]) == ["4", "1"]
    assert df.loc[0, "text_full"] == "Worker fell from ladder climbing ladder"
    assert list(df["year"]) == [2023, 2024]


def test_harmonised_division_keeps_missing_codes_missing():
    import numpy as np
    from safetylens.data_prep import harmonised_division
    out = harmonised_division(pd.Series([42.0, np.nan, 13.0, 1311.0, 64.0]))
    assert out.iloc[1] is pd.NA
    assert list(out.drop(index=1)) == ["4", "6", "6", "6"]
