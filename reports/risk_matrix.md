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
| cases_without_usable_event_code_% | 0.0 |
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
| 6 | Cement & concrete products | Contact | 1,820 | 2.16 (2.05–2.37) | 7.6 (6.4–9.0) | 16.4 (14.4–19.6) | 26.4% | 5 | 10 |
| 7 | Warehousing & storage | Contact | 32,272 | 1.44 (1.39–1.48) | 10.6 (9.9–11.1) | 15.2 (14.1–16.2) | 34.3% | 4 | 10 |
| 8 | Other | Falls | 210,943 | 0.76 (0.70–0.79) | 19.4 (19.1–19.7) | 14.6 (13.4–15.4) | 45.5% | 42 | 16 |
| 9 | Primary metals (incl. steel) | Contact | 6,164 | 2.16 (2.03–2.32) | 6.5 (5.9–7.2) | 14.0 (12.6–15.7) | 23.8% | 5 | 5 |
| 10 | Other | Contact | 470,818 | 1.69 (1.56–1.77) | 8.2 (8.0–8.4) | 13.8 (12.7–14.7) | 27.9% | 155 | 10 |
| 11 | Construction | Contact | 9,248 | 1.65 (1.55–1.75) | 8.3 (7.5–9.0) | 13.7 (12.1–15.2) | 25.8% | 6 | 10 |
| 12 | Fabricated metal products | Contact | 15,811 | 2.07 (2.01–2.14) | 6.5 (6.1–6.8) | 13.4 (12.6–14.3) | 24.6% | 6 | 5 |
| 13 | Cement & concrete products | Overexertion | 758 | 0.92 (0.82–1.01) | 13.8 (11.6–16.3) | 12.7 (10.4–15.4) | 31.4% | 0 | 12 |
| 14 | Chemical manufacturing | Falls | 178 | 0.52 (0.39–0.57) | 23.2 (15.3–31.8) | 12.0 (6.9–16.4) | 50.0% | 0 | 15 |
| 15 | Warehousing & storage | Falls | 13,093 | 0.58 (0.56–0.60) | 19.3 (18.3–20.2) | 11.3 (10.4–12.1) | 41.8% | 1 | 16 |

Cells with < 30 cases (not levelled): Chemical manufacturing · Transportation (11), Chemical manufacturing · Violence (4), Cement & concrete products · Violence (8), Cement & concrete products · Fires (11), Primary metals (incl. steel) · Violence (15), Chemical manufacturing · Fires (1), Warehousing & storage · Fires (13)

## Caveats

- Event type is OSHA's *predicted* code (`event_code_pred`), not a verified manual code.
- incident_outcome meaning assumed from the Form 300 column order – verify in the data dictionary.
- Denominator = hours of establishments with ≥ 1 case in the case-detail data (zero-case establishments missing → rates overstated; size of this bias in the Data table, from 300A).
- Days away capped at 180 (OSHA recording rule); deaths add no days, so fatal risk is shown separately.
- 'Other' pools every non-target industry and is heterogeneous.
- Descriptive, for prioritising where to look. Not a site risk assessment and not a substitute for HIRA.