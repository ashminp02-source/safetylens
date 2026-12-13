# Phase 9 – Robustness of the incident auto-coder

Random sample of 5,000 reports from the 2024–25 test set (seed 0); the same reports are
re-scored after each change. Paired bootstrap (1000 resamples) for the change in macro-F1.
"Flipped" = share of reports whose predicted class differs from the prediction on the clean text.
Models were not retrained or tuned for this test.

## A. Perturbed test reports

### TF-IDF + LR

| Variant | Words (mean) | Macro-F1 | Δ vs clean (95% CI) | Accuracy | Flipped | Auto-coded ≥ 0.9 (acc.) |
|---|---|---|---|---|---|---|
| clean | 39 | 0.896 | – | 0.940 | 0.0% | 87.1% (97.7%) |
| typos 5% of words | 39 | 0.893 | -0.004 (-0.012 to +0.004) | 0.936 | 1.3% | 86.4% (97.4%) |
| typos 15% of words | 39 | 0.875 | -0.022 (-0.033 to -0.012) | 0.926 | 2.8% | 85.1% (97.3%) |
| first 12 words only | 12 | 0.509 | -0.387 (-0.413 to -0.363) | 0.669 | 31.6% | 46.5% (88.2%) |
| first sentence only | 18 | 0.655 | -0.242 (-0.267 to -0.220) | 0.765 | 21.5% | 60.1% (92.9%) |
| lower case, no punctuation | 39 | 0.896 | +0.000 (+0.000 to +0.000) | 0.940 | 0.0% | 87.1% (97.7%) |
| British/Indian vocabulary | 40 | 0.878 | -0.018 (-0.028 to -0.009) | 0.921 | 4.2% | 84.6% (97.1%) |

British/Indian vocabulary, only the 4975 reports that contained a replaced term: accuracy 0.939 → 0.921, 4.2% of predictions changed.

### DistilBERT

| Variant | Words (mean) | Macro-F1 | Δ vs clean (95% CI) | Accuracy | Flipped | Auto-coded ≥ 0.9 (acc.) |
|---|---|---|---|---|---|---|
| clean | 39 | 0.916 | – | 0.953 | 0.0% | 93.4% (97.8%) |
| typos 5% of words | 39 | 0.906 | -0.010 (-0.019 to -0.003) | 0.949 | 1.1% | 93.0% (97.6%) |
| typos 15% of words | 39 | 0.901 | -0.015 (-0.025 to -0.004) | 0.946 | 2.6% | 92.0% (97.4%) |
| first 12 words only | 12 | 0.532 | -0.384 (-0.412 to -0.356) | 0.696 | 29.7% | 64.7% (84.4%) |
| first sentence only | 18 | 0.673 | -0.243 (-0.269 to -0.222) | 0.780 | 20.6% | 78.4% (87.9%) |
| lower case, no punctuation | 39 | 0.918 | +0.001 (-0.004 to +0.006) | 0.954 | 1.5% | 92.9% (97.9%) |
| British/Indian vocabulary | 40 | 0.917 | +0.000 (-0.004 to +0.005) | 0.952 | 1.0% | 92.7% (97.8%) |

British/Indian vocabulary, only the 4975 reports that contained a replaced term: accuracy 0.953 → 0.952, 1.0% of predictions changed.

Notes
- Typos: each word longer than 3 letters is changed with the given probability (swap, drop or double a letter).
- Truncation imitates terse reports; the labels still come from the full OSHA narrative, so some
  truncated texts no longer contain the information needed – a drop is expected.
- Vocabulary list (`src/safetylens/perturb.py`) was chosen by the author; it is not a validated dialect model.

## B. Challenge set (30 hand-written narratives)

Expected codes drafted with AI assistance from OIICS rules and reviewed by the author (accepted without changes). 30 items are a
qualitative probe only – a 95% CI on 30 items is roughly ±15 percentage points.

| Model | Correct | informal | multi_event | negation | regional | short | Wrong with conf ≥ 0.9 |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 28/30 | 2/2 | 2/3 | 4/4 | 14/15 | 6/6 | 1 |
| DistilBERT | 28/30 | 2/2 | 1/3 | 4/4 | 15/15 | 6/6 | 1 |

Items at least one model got wrong (division codes: 1 = Violence, 2 = Transportation, 3 = Fires, 4 = Falls, 5 = Exposure, 6 = Contact, 7 = Overexertion):

| ID | Kind | Narrative | Expected | TF-IDF + LR | DistilBERT |
|---|---|---|---|---|---|
| X08 | regional | Worker became unconscious inside the effluent tank due to hydrogen sulphide gas. | 5 | 3 (0.87) | 5 (1.00) |
| X28 | multi_event | Worker fell from the ladder after receiving an electric shock from the overhead line. | 5 | 5 (0.97) | 4 (0.82) |
| X29 | multi_event | The van collided with a gas tank causing an explosion that burned the driver. | 2 | 3 (1.00) | 3 (0.97) |

Full predictions: `reports/challenge_set_predictions.csv`.
