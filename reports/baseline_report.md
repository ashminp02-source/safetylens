# Phase 6 – Baseline results (OIICS event division)

Test set: SIR reports dated 2024–2025, n = 18,533. Train: ≤ 2022 (n = 78,575); validation: 2023 (n = 8,887).

| Model | Macro-F1 (95% CI) | Weighted-F1 | Accuracy |
|---|---|---|---|
| majority | 0.088 (0.088–0.089) | 0.278 | 0.449 |
| keyword_rules | 0.570 (0.556–0.583) | 0.711 | 0.703 |
| tfidf_logreg | 0.860 (0.850–0.869) | 0.930 | 0.928 |

TF-IDF + LR: C = 8.0, expected calibration error = 0.013, inference = 0.062 ms/report (CPU).

## Per-class (TF-IDF + LR)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Violence and other injuries by persons or animals | 0.451 | 0.937 | 0.609 | 237 |
| Transportation incidents | 0.808 | 0.854 | 0.831 | 1718 |
| Fires and explosions | 0.906 | 0.862 | 0.884 | 348 |
| Falls, slips, trips | 0.958 | 0.958 | 0.958 | 6158 |
| Exposure to harmful substances or environments | 0.938 | 0.975 | 0.956 | 1492 |
| Contact with objects and equipment | 0.964 | 0.917 | 0.940 | 8316 |
| Overexertion and bodily reaction | 0.826 | 0.864 | 0.844 | 264 |

## Confidence threshold (human review of the rest)

| Threshold | Auto-coded % | Accuracy of auto-coded % |
|---|---|---|
| 0.0 | 100.0 | 92.8 |
| 0.5 | 98.1 | 93.6 |
| 0.7 | 91.8 | 95.7 |
| 0.8 | 87.5 | 96.5 |
| 0.9 | 79.5 | 97.4 |

## Per sector

| Sector | n | Macro-F1 | Accuracy |
|---|---|---|---|
| Cement & concrete products | 156 | 0.767 | 0.949 |
| Chemical manufacturing | 307 | 0.764 | 0.938 |
| Construction | 3386 | 0.820 | 0.939 |
| Fabricated metal products | 871 | 0.853 | 0.964 |
| Motor vehicles & parts | 237 | 0.970 | 0.962 |
| Other | 12728 | 0.860 | 0.921 |
| Primary metals (incl. steel) | 429 | 0.861 | 0.951 |
| Warehousing & storage | 419 | 0.875 | 0.900 |

## Top words per class (TF-IDF + LR)

- **Violence and other injuries by persons or animals**: bit, patient, shot, assaulted, attacked, bite, bitten, was bitten, by, altercation, stung, snake
- **Transportation incidents**: forklift, struck, vessel, barge, driving, ship, riding, backed, truck, vehicle, operating, boat
- **Fires and explosions**: exploded, fire, ignited, explosion, burns, tire, gas, occurred, burned, blew up, blew, ruptured
- **Falls, slips, trips**: fell, tripped, employee fell, slipped, he fell, fall, and fell, employee slipped, feet, tripped over, slipped on, ladder
- **Exposure to harmful substances or environments**: heat, dehydration, burns, hot, shocked, burned, electrical, shock, burn, splashed, chemical, arc flash
- **Contact with objects and equipment**: fell on, finger, fingertip, amputation, amputated, machine, saw, nail, caught, and struck, struck, the
- **Overexertion and bodily reaction**: hernia, lifting, back, pain, twisted, heart attack, heart, felt, pop, attack, suffered hernia, strain

![confusion matrix](figures/cm_tfidf_lr.png)

Error sample for manual review: `reports/baseline_errors_sample.csv`.