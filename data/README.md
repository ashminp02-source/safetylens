# Data

Nothing in `data/raw/` is committed to Git. Download each file yourself and place it here.

| File to save in `data/raw/` | Source | Notes |
|---|---|---|
| `sir/` (the full SIR download – CSV or Excel) | https://www.osha.gov/severe-injury-reports → "Download the full SIR data set" | Federal-OSHA jurisdiction only; 2015 onwards |
| `ita_summary/` (ITA 300A summary CSV(s)) | https://www.osha.gov/itadata | Contains total hours worked per establishment |
| `ita_case/` (ITA case detail CSV(s)) | https://www.osha.gov/itadata | Collected since 2023; data dictionary: https://www.osha.gov/sites/default/files/case_detail_data_dictionary_2026.pdf |

For the planned PPE add-on (not built), candidate open datasets are Ultralytics Construction-PPE and
SH17 (https://github.com/ahmadmughees/SH17dataset, CC BY-NC-SA 4.0).

After downloading, run `python scripts/inspect_data.py` to check that the files load.
