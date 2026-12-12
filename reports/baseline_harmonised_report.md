# TF-IDF baselines – labels: label_h, C grid: [2.0, 8.0, 32.0, 64.0], class weight: balanced

Test set: SIR reports dated 2024–2025, n = 18,533. Train: ≤ 2022 (n = 78,575); validation: 2023 (n = 8,887).

| Model | Macro-F1 (95% CI) | Weighted-F1 | Accuracy |
|---|---|---|---|
| majority | 0.088 (0.088–0.089) | 0.278 | 0.449 |
| keyword_rules | 0.570 (0.556–0.583) | 0.711 | 0.703 |
| tfidf_logreg | 0.894 (0.885–0.902) | 0.939 | 0.939 |

TF-IDF + LR: C = 64.0, expected calibration error = 0.020, inference = 0.063 ms/report (CPU). Validation macro-F1 0.916.
Macro-F1 on test records whose narrative does not mention animals/insects: 0.895 (n = 18,168).

## Per-class (TF-IDF + LR)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Violence and other injuries by persons or animals | 0.754 | 0.920 | 0.829 | 237 |
| Transportation incidents | 0.838 | 0.831 | 0.835 | 1718 |
| Fires and explosions | 0.927 | 0.845 | 0.884 | 348 |
| Falls, slips, trips | 0.955 | 0.960 | 0.957 | 6158 |
| Exposure to harmful substances or environments | 0.937 | 0.974 | 0.955 | 1492 |
| Contact with objects and equipment | 0.958 | 0.948 | 0.953 | 8316 |
| Overexertion and bodily reaction | 0.854 | 0.841 | 0.847 | 264 |

## Confidence threshold (human review of the rest)

| Threshold | Auto-coded % | Accuracy of auto-coded % |
|---|---|---|
| 0.0 | 100.0 | 93.9 |
| 0.5 | 99.3 | 94.3 |
| 0.7 | 95.0 | 95.8 |
| 0.8 | 92.1 | 96.7 |
| 0.9 | 87.6 | 97.6 |

## Per sector

| Sector | n | Macro-F1 | Accuracy |
|---|---|---|---|
| Cement & concrete products | 156 | 0.749 | 0.929 |
| Chemical manufacturing | 307 | 0.899 | 0.945 |
| Construction | 3386 | 0.846 | 0.941 |
| Fabricated metal products | 871 | 0.850 | 0.963 |
| Motor vehicles & parts | 237 | 0.973 | 0.966 |
| Other | 12728 | 0.895 | 0.936 |
| Primary metals (incl. steel) | 429 | 0.885 | 0.963 |
| Warehousing & storage | 419 | 0.952 | 0.921 |

## Top words per class (TF-IDF + LR)

- **Violence and other injuries by persons or animals**: patient, shot, assaulted, altercation, was shot, stabbed, client, intentionally, fight, punched, discharged, resident
- **Transportation incidents**: forklift, struck, vessel, driving, barge, ship, backed, riding, truck, employee fell, vehicle, operating
- **Fires and explosions**: exploded, fire, ignited, explosion, burns, occurred, tire, gas, blew up, burned, blew, ruptured
- **Falls, slips, trips**: fell, tripped, employee fell, he fell, slipped, fall, and fell, employee slipped, tripped over, she fell, slipped on, feet
- **Exposure to harmful substances or environments**: heat, dehydration, burns, shocked, burned, hot, electrical, shock, burn, arc flash, chemical, splashed
- **Contact with objects and equipment**: fell on, finger, fingertip, nail, dog, amputation, stung, amputated, the forklift, saw, bite, by falling
- **Overexertion and bodily reaction**: hernia, lifting, back, pain, heart attack, twisted, heart, while lifting, suffered hernia, felt, pop, strain

![confusion matrix](figures/cm_tfidf_lr_harmonised.png)

Error sample for manual review: `reports/baseline_harmonised_errors_sample.csv`.