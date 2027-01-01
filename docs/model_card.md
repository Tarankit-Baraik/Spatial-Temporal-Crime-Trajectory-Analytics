# Model card

## Model

| | |
|---|---|
| Name | High-crime day forecast for Chicago community areas |
| Type | LightGBM count model, converted to a calibrated probability |
| Version | `lightgbm_count-h8-46dbcc3b943f` (model, horizon in days, data snapshot) |
| Predicts | The number of reported crimes in one community area on one day, 8 days ahead, and the chance that it exceeds the area's usual busy level |
| Trained on | April 2021 to 2023-12-24, 77 areas |
| Tested on | 2024 and 2025 |

## Intended use

- Learning and demonstration: forecasting with a publishing delay, leakage control, calibration, honest model comparison.
- Describing how reported crime varies over time and between areas.

## Do not use it for

- **Directing police patrols or enforcement.** The data records where crime is reported and policed. A model trained on it sends attention back to the same places, which creates more records there. This loop can grow without any change in actual crime.
- **Decisions about people or property:** housing, insurance, lending, hiring or school choice.
- **Ranking areas by danger.** "High" means busy for that area, not dangerous compared with others.
- **Acting on a single day.** Most flagged days turn out normal.

## Performance on 2024 and 2025

| | Served model | Poisson formula | Original model |
|---|---|---|---|
| PR-AUC (base rate 0.278) | 0.455 | 0.424 | 0.377 |
| ROC-AUC | 0.676 | 0.650 | 0.605 |
| ROC-AUC within one area, average | 0.604 | 0.570 | 0.586 |
| Brier score, lower is better | 0.186 | 0.189 | 0.200 |

At the chosen cutoff: precision 0.37, recall 0.70, and 45% of normal days are flagged by mistake.

80% count intervals contain 81.8% of the actual counts.

## Performance by group

| Group | ROC-AUC | False alarm rate | Miss rate |
|---|---|---|---|
| Quiet areas | 0.62 | 0.35 | 0.47 |
| Medium areas | 0.64 | 0.61 | 0.21 |
| Busy areas | 0.73 | 0.42 | 0.25 |
| Summer | 0.66 | 0.64 | 0.17 |
| Winter | 0.67 | 0.27 | 0.51 |
| 2024 | 0.67 | 0.53 | 0.24 |
| 2025 | 0.67 | 0.38 | 0.37 |

Results for all 77 areas are on the site's "Wrong calls" page. No demographic data was used, so fairness between groups of people was **not** tested.

## Inputs

Published crime counts of the area and its neighbors, the calendar, weather of the predicted day, and averages of the area's past. No data about individual people. Arrests are not used.

## Known weaknesses

- Its probabilities were too high in all eight quarters of the test years, by 4 points on average. Its ranking stayed stable (ROC-AUC 0.65 to 0.67 per quarter).
- One cutoff for all areas flags some areas almost every day and others almost never. One cutoff per area is fairer but lowers F1 from 0.487 to 0.468.
- It uses the weather of the predicted day. With only the seasonal average, PR-AUC falls from 0.455 to 0.447.

More: [`limitations.md`](limitations.md).

## Before any real use

This project has no live data feed, monitoring or retraining. A real deployment would first need a check of input drift and calibration on new data, regular retraining, a person responsible for the model, and a review of the effects on the communities concerned.
