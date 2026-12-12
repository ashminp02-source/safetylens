# Data

Nothing in `data/raw/` is committed to Git. Download each file yourself and place it here.

| File to save in `data/raw/` | Source | Notes |
|---|---|---|
| `sir/` (the full SIR download – CSV or Excel) | https://www.osha.gov/severe-injury-reports → "Download the full SIR data set" | Federal-OSHA jurisdiction only; 2015 onwards |
| `ita_summary/` (ITA 300A summary CSV(s)) | https://www.osha.gov/itadata | Contains total hours worked per establishment |
| `ita_case/` (ITA case detail CSV(s)) | https://www.osha.gov/itadata | Collected since 2023; data dictionary: https://www.osha.gov/sites/default/files/case_detail_data_dictionary_2026.pdf |

PPE image datasets are downloaded automatically by Ultralytics (Construction-PPE) or
from https://github.com/ahmadmughees/SH17dataset (SH17, CC BY-NC-SA 4.0) in Phase 6.

After downloading, run `python scripts/inspect_data.py` and paste its output into
`docs/phase_log.md` under Phase 3.
