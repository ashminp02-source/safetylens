# DistilBERT – labels: label_h

Train n = 3,000 (≤ 2022), validation n = 8,887 (2023), test n = 18,533 (2024–25). Device: cuda. Selected epoch 1 of 1 on validation.

| Metric | Value |
|---|---|
| Macro-F1 (95% CI) | 0.367 (0.364–0.370) |
| Weighted-F1 | 0.757 |
| Accuracy | 0.818 |
| Expected calibration error | 0.125 |
| Macro-F1 without animal narratives | 0.367 |
| Inference | 21.46 ms/report (cuda) |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Violence and other injuries by persons or animals | 0.000 | 0.000 | 0.000 | 237 |
| Transportation incidents | 0.000 | 0.000 | 0.000 | 1718 |
| Fires and explosions | 0.000 | 0.000 | 0.000 | 348 |
| Falls, slips, trips | 0.846 | 0.981 | 0.909 | 6158 |
| Exposure to harmful substances or environments | 0.788 | 0.789 | 0.789 | 1492 |
| Contact with objects and equipment | 0.802 | 0.955 | 0.872 | 8316 |
| Overexertion and bodily reaction | 0.000 | 0.000 | 0.000 | 264 |

## Training history

| Epoch | Train loss | Validation macro-F1 | Minutes |
|---|---|---|---|
| 1 | 0.9901 | 0.3681 | 6.2 |

## Confidence threshold

| Threshold | Auto-coded % | Accuracy of auto-coded % |
|---|---|---|
| 0.0 | 100.0 | 81.8 |
| 0.5 | 84.2 | 87.5 |
| 0.7 | 75.0 | 92.6 |
| 0.8 | 63.7 | 96.7 |
| 0.9 | 0.3 | 100.0 |

![confusion matrix](figures/cm_distilbert_smoke.png)