# DistilBERT – labels: label_h

Train n = 78,575 (≤ 2022), validation n = 8,887 (2023), test n = 18,533 (2024–25). Device: cuda. Selected epoch 2 of 2 on validation.

| Metric | Value |
|---|---|
| Macro-F1 (95% CI) | 0.920 (0.912–0.928) |
| Weighted-F1 | 0.954 |
| Accuracy | 0.955 |
| Expected calibration error | 0.022 |
| Macro-F1 without animal narratives | 0.919 |
| Inference | 12.59 ms/report (cuda) |

## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Violence and other injuries by persons or animals | 0.790 | 0.954 | 0.864 | 237 |
| Transportation incidents | 0.894 | 0.842 | 0.867 | 1718 |
| Fires and explosions | 0.923 | 0.899 | 0.911 | 348 |
| Falls, slips, trips | 0.964 | 0.977 | 0.970 | 6158 |
| Exposure to harmful substances or environments | 0.966 | 0.971 | 0.969 | 1492 |
| Contact with objects and equipment | 0.965 | 0.964 | 0.965 | 8316 |
| Overexertion and bodily reaction | 0.930 | 0.860 | 0.894 | 264 |

## Training history

| Epoch | Train loss | Validation macro-F1 | Minutes |
|---|---|---|---|
| 1 | 0.2674 | 0.9359 | 81.7 |
| 2 | 0.1004 | 0.9455 | 81.7 |

## Confidence threshold

| Threshold | Auto-coded % | Accuracy of auto-coded % |
|---|---|---|
| 0.0 | 100.0 | 95.5 |
| 0.5 | 99.8 | 95.6 |
| 0.7 | 97.2 | 96.7 |
| 0.8 | 95.8 | 97.2 |
| 0.9 | 93.3 | 97.8 |

![confusion matrix](figures/cm_distilbert_harmonised.png)