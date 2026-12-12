# Model comparison – TF-IDF + LR vs DistilBERT (same 2024–25 test set, harmonised labels)

n = 18,533. Both models were selected on 2023 validation; this comparison tunes nothing.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| TF-IDF + LR | 0.894 | 0.939 |
| DistilBERT | 0.920 | 0.955 |

## Is the gain real?

- Paired bootstrap (1000 resamples): Δ macro-F1 = +0.026 (95% CI +0.019 to +0.032); DistilBERT better in 100.0% of resamples.
- McNemar (exact): DistilBERT right & TF-IDF wrong = 529, TF-IDF right & DistilBERT wrong = 240, p = 7.6e-26. Both wrong = 600.

## Largest confusions (true → predicted), counts

| True | Predicted | TF-IDF | DistilBERT | Change |
|---|---|---|---|---|
| Contact | Transportation | 214 | 133 | -81 |
| Transportation | Contact | 176 | 182 | +6 |
| Contact | Falls | 145 | 108 | -37 |
| Falls | Contact | 113 | 70 | -43 |
| Transportation | Falls | 95 | 76 | -19 |
| Falls | Transportation | 54 | 37 | -17 |
| Contact | Violence | 48 | 41 | -7 |
| Falls | Exposure | 41 | 11 | -30 |
| Fires | Exposure | 26 | 13 | -13 |
| Falls | Overexertion | 24 | 10 | -14 |
| Overexertion | Falls | 24 | 22 | -2 |
| Fires | Contact | 23 | 18 | -5 |

## Per sector (macro-F1)

| Sector | n | TF-IDF | DistilBERT |
|---|---|---|---|
| Other | 12,728 | 0.895 | 0.920 |
| Construction | 3,386 | 0.846 | 0.885 |
| Fabricated metal products | 871 | 0.850 | 0.861 |
| Primary metals (incl. steel) | 429 | 0.885 | 0.891 |
| Warehousing & storage | 419 | 0.952 | 0.957 |
| Chemical manufacturing | 307 | 0.899 | 0.972 |
| Motor vehicles & parts | 237 | 0.973 | 0.974 |
| Cement & concrete products | 156 | 0.749 | 0.755 |

Small sectors have wide uncertainty; treat their differences as indicative only.

## Agreement as a human-review signal

- Models agree on 95.6% of reports; accuracy on those 96.9%.
- On disagreements: DistilBERT right 64.5%, TF-IDF right 29.3%.
- Same review workload (4.4% sent to a human): 'auto-code only if both agree' → 96.9% accuracy on the rest; 'DistilBERT confidence cut' → 97.2%.

Note: accuracy is measured against OSHA's codes, which are themselves human judgements, not ground truth.