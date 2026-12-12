# O3 – Transfer of SIR-trained coders to ITA case narratives

Reference: OSHA `event_code_pred` division (harmonised: animal major group 13 → division 6). It is an OSHA-provided **predicted** code, so these are agreement figures between two automated coders, not accuracy. No tuning on ITA data.

## Preparation

| Step | Cases |
|---|---|
| raw_cases | 1,579,583 |
| excluded_empty_narrative | 14,388 |
| excluded_no_predicted_event | 120,941 |
| excluded_nonclassifiable_event | 0 |
| excluded_unknown_division | 0 |
| excluded_duplicate_case | 6,823 |
| final_cases | 1,437,431 |
| excluded_text_in_sir_train | 63 |
| eligible_cases | 1,437,368 |

## Agreement with OSHA's predicted code

| Model / text | n | Cohen's κ (95% CI) | Raw agreement |
|---|---|---|---|
| TF-IDF, what_happened, all eligible cases | 1,437,368 | 0.684 (0.683–0.685) | 76.3% |
| TF-IDF, what_happened, sample | 50,000 | 0.683 (0.677–0.688) | 76.2% |
| TF-IDF, + before_incident + object, sample | 50,000 | 0.726 (0.722–0.730) | 79.3% |
| DistilBERT, what_happened, sample | 50,000 | 0.733 (0.728–0.738) | 80.2% |
| DistilBERT, + before_incident + object, sample | 50,000 | 0.742 (0.738–0.747) | 80.8% |

TF-IDF vs DistilBERT on the sample: κ = 0.727.

## Per class (DistilBERT, what_happened, sample)

| Division | Share in reference | Share in model | Model agrees with ref (precision) | Ref recovered (recall) |
|---|---|---|---|---|
| Violence | 4.1% | 3.4% | 0.815 | 0.683 |
| Transportation | 2.8% | 3.1% | 0.665 | 0.735 |
| Fires | 0.0% | 0.1% | 0.321 | 0.750 |
| Falls | 16.8% | 17.2% | 0.871 | 0.892 |
| Exposure | 11.7% | 7.2% | 0.863 | 0.530 |
| Contact | 30.6% | 39.8% | 0.691 | 0.900 |
| Overexertion | 34.0% | 29.2% | 0.915 | 0.785 |

## Agreement by model confidence

| Confidence | Share of cases | Agreement |
|---|---|---|
| 0.0–0.5 | 4.0% | 31.1% |
| 0.5–0.7 | 7.1% | 47.4% |
| 0.7–0.9 | 10.8% | 59.5% |
| 0.9–1.0 | 78.2% | 88.6% |

## TF-IDF per sector (all eligible cases)

| Sector | n | κ |
|---|---|---|
| Other | 1,213,229 | 0.680 |
| Warehousing & storage | 111,512 | 0.675 |
| Motor vehicles & parts | 51,937 | 0.646 |
| Fabricated metal products | 27,256 | 0.740 |
| Construction | 17,991 | 0.774 |
| Primary metals (incl. steel) | 10,902 | 0.704 |
| Cement & concrete products | 3,562 | 0.773 |
| Chemical manufacturing | 979 | 0.753 |

TF-IDF per filing year: 2023: κ 0.694 (n 793,348), 2024: κ 0.671 (n 643,679)

Interpretation notes:
- SIR covers only severe injuries (hospitalisation/amputation/eye loss); ITA covers all recordable cases, so class shares differ strongly (e.g. overexertion). Disagreement mixes model error, reference error and domain shift; `reports/transfer_ita_disagreements.csv` is for manual review of which.
- κ is chance-corrected agreement; common rule-of-thumb bands (Landis & Koch) are descriptive only.