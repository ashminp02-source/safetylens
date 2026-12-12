# TF-IDF baselines – labels: label_h, C grid: [2.0, 8.0, 32.0, 64.0], class weight: none

Test set: SIR reports dated 2024–2025, n = 18,533. Train: ≤ 2022 (n = 78,575); validation: 2023 (n = 8,887).

| Model | Macro-F1 (95% CI) | Weighted-F1 | Accuracy |
|---|---|---|---|
| majority | 0.088 (0.088–0.089) | 0.278 | 0.449 |
| keyword_rules | 0.570 (0.556–0.583) | 0.711 | 0.703 |
| tfidf_logreg | 0.891 (0.882–0.900) | 0.937 | 0.938 |

TF-IDF + LR: C = 64.0, expected calibration error = 0.026, inference = 0.064 ms/report (CPU). Validation macro-F1 0.909.
Macro-F1 on test records whose narrative does not mention animals/insects: 0.892 (n = 18,168).

## Per-class (TF-IDF + LR)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Violence and other injuries by persons or animals | 0.812 | 0.873 | 0.842 | 237 |
| Transportation incidents | 0.871 | 0.777 | 0.822 | 1718 |
| Fires and explosions | 0.953 | 0.807 | 0.874 | 348 |
| Falls, slips, trips | 0.952 | 0.963 | 0.957 | 6158 |
| Exposure to harmful substances or environments | 0.939 | 0.971 | 0.955 | 1492 |
| Contact with objects and equipment | 0.943 | 0.959 | 0.951 | 8316 |
| Overexertion and bodily reaction | 0.915 | 0.776 | 0.840 | 264 |

## Confidence threshold (human review of the rest)

| Threshold | Auto-coded % | Accuracy of auto-coded % |
|---|---|---|
| 0.0 | 100.0 | 93.8 |
| 0.5 | 99.4 | 94.1 |
| 0.7 | 95.6 | 95.8 |
| 0.8 | 93.2 | 96.5 |
| 0.9 | 89.1 | 97.4 |

## Per sector

| Sector | n | Macro-F1 | Accuracy |
|---|---|---|---|
| Cement & concrete products | 156 | 0.800 | 0.942 |
| Chemical manufacturing | 307 | 0.891 | 0.945 |
| Construction | 3386 | 0.851 | 0.939 |
| Fabricated metal products | 871 | 0.842 | 0.963 |
| Motor vehicles & parts | 237 | 0.974 | 0.975 |
| Other | 12728 | 0.894 | 0.935 |
| Primary metals (incl. steel) | 429 | 0.874 | 0.958 |
| Warehousing & storage | 419 | 0.932 | 0.897 |

## Top words per class (TF-IDF + LR)

- **Violence and other injuries by persons or animals**: patient, assaulted, shot, altercation, was shot, discharged, stabbed, client, by, punched, resident, an altercation
- **Transportation incidents**: forklift, struck, driving, vessel, barge, backed, ship, riding, truck, employee fell, vehicle, operating
- **Fires and explosions**: exploded, fire, ignited, explosion, burns, tire, gas, burned, occurred, blew up, burning, blew
- **Falls, slips, trips**: fell, tripped, employee fell, he fell, slipped, fall, and fell, employee slipped, tripped over, she fell, slipped on, after falling
- **Exposure to harmful substances or environments**: heat, dehydration, burns, shocked, burned, hot, shock, burn, electrical, splashed, frostbite, chemical
- **Contact with objects and equipment**: fell on, finger, fingertip, nail, dog, stung, bite, by falling, amputation, amputated, fell onto, blade
- **Overexertion and bodily reaction**: hernia, lifting, back, pain, twisted, heart attack, heart, suffered hernia, while lifting, suffered back, while, attack

![confusion matrix](figures/cm_tfidf_lr_harmonised_noweight.png)

Error sample for manual review: `reports/baseline_harmonised_noweight_errors_sample.csv`.