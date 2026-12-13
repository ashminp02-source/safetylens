# O5 – Data-derived risk matrix (OSHA ITA case detail, 2023–24)

Likelihood = cases per 200,000 h; severity = days away per case (capped at 180); risk = days away per 200,000 h. Smoothed values (empirical Bayes / credibility, k = 30 cases) are used for levels; raw values and 95% establishment-bootstrap CIs are in `reports/risk_matrix_cells.csv`. Levels are quintiles across cells – relative to these data, not an absolute or standard scale.

## Data

| Item | Value |
|---|---|
| raw_cases | 1,579,583 |
| excluded_no_data_year | 0 |
| excluded_incident_year_not_data_year | 1,505 |
| excluded_duplicate_case | 15,944 |
| excluded_implausible_hours | 13,884 |
| cases_used | 1,548,250 |
| cases_without_usable_event_code_% | 7.9 |
| units_establishment_years | 154,077 |
| units_with_inconsistent_hours | 0 |
| 300A_estabs_100plus_zero_case_share_% | 11.2 |
| 300A_estabs_100plus_zero_case_hours_share_% | 1.6 |
| units_matched_to_300A | 101,130 |
| case_detail_cases_vs_300A_recordables_matched_% | 94.0 |

## Highest-risk cells (days away per 200,000 h, smoothed)

| # | Sector | Event | Cases | Rate /200k h (95% CI) | Days away per case (95% CI) | Days-away rate (95% CI) | DAFW share | Deaths | L×S |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Warehousing & storage | Overexertion | 64,071 | 2.85 (2.75–2.98) | 10.4 (9.5–11.3) | 29.8 (26.9–32.2) | 27.0% | 0 | 10 |
| 2 | Other | Overexertion | 382,505 | 1.37 (1.26–1.44) | 17.5 (17.2–17.9) | 24.0 (21.9–25.6) | 40.9% | 0 | 20 |
| 3 | Motor vehicles & parts | Overexertion | 19,567 | 1.31 (1.13–1.48) | 14.2 (12.0–16.0) | 18.6 (14.2–22.8) | 30.3% | 0 | 15 |
| 4 | Construction | Falls | 3,881 | 0.69 (0.64–0.75) | 26.1 (24.2–28.3) | 18.0 (16.1–20.2) | 46.0% | 9 | 20 |
| 5 | Cement & concrete products | Falls | 722 | 0.86 (0.78–0.96) | 19.4 (16.4–22.0) | 16.6 (14.3–19.9) | 40.6% | 0 | 16 |
| 6 | Other | Falls | 210,943 | 0.76 (0.70–0.79) | 19.4 (19.1–19.7) | 14.6 (13.4–15.4) | 45.5% | 42 | 16 |
| 7 | Cement & concrete products | Contact | 1,685 | 1.97 (1.90–2.22) | 7.1 (6.1–8.4) | 14.0 (12.1–17.2) | 25.5% | 5 | 10 |
| 8 | Warehousing & storage | Contact | 28,809 | 1.28 (1.24–1.32) | 10.3 (9.6–10.8) | 13.2 (12.1–14.0) | 34.0% | 2 | 10 |
| 9 | Primary metals (incl. steel) | Contact | 5,853 | 2.04 (1.94–2.20) | 6.4 (5.8–7.1) | 13.0 (11.8–14.6) | 23.9% | 4 | 5 |
| 10 | Cement & concrete products | Overexertion | 758 | 0.92 (0.82–1.01) | 13.8 (11.6–16.3) | 12.7 (10.4–15.4) | 31.4% | 0 | 12 |
| 11 | Fabricated metal products | Contact | 15,007 | 1.97 (1.92–2.03) | 6.3 (5.9–6.7) | 12.3 (11.6–13.3) | 24.5% | 4 | 5 |
| 12 | Chemical manufacturing | Falls | 178 | 0.52 (0.39–0.57) | 23.2 (15.3–31.8) | 12.0 (6.9–16.4) | 50.0% | 0 | 15 |
| 13 | Construction | Contact | 8,630 | 1.54 (1.44–1.64) | 7.8 (7.0–8.5) | 12.0 (10.6–13.4) | 25.0% | 3 | 10 |
| 14 | Warehousing & storage | Falls | 13,093 | 0.58 (0.56–0.60) | 19.3 (18.3–20.2) | 11.3 (10.4–12.1) | 41.8% | 1 | 16 |
| 15 | Other | Contact | 355,667 | 1.27 (1.17–1.34) | 8.4 (8.2–8.6) | 10.8 (9.8–11.4) | 30.9% | 64 | 10 |

Cells with < 30 cases (not levelled): Chemical manufacturing · Transportation (11), Chemical manufacturing · Violence (4), Cement & concrete products · Violence (8), Cement & concrete products · Fires (11), Primary metals (incl. steel) · Violence (15), Chemical manufacturing · Fires (1), Warehousing & storage · Fires (13)

## Caveats

- Event type is OSHA's *predicted* code (`event_code_pred`), not a verified manual code.
- incident_outcome meaning assumed from the Form 300 column order – verify in the data dictionary.
- Denominator = hours of establishments with ≥ 1 case in the case-detail data (zero-case establishments missing → rates overstated; size of this bias in the Data table, from 300A).
- Days away capped at 180 (OSHA recording rule); deaths add no days, so fatal risk is shown separately.
- 'Other' pools every non-target industry and is heterogeneous.
- Descriptive, for prioritising where to look. Not a site risk assessment and not a substitute for HIRA.