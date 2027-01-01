# Methodology

Every setting named here lives in [`config.yaml`](../config.yaml). Results are in [`findings.md`](findings.md), limits in [`limitations.md`](limitations.md).

## Question and unit of analysis

Will a Chicago community area have an unusually busy day?

- **Unit:** community area × date. 77 areas × 1,826 days (2021-01-01 to 2025-12-31) = 140,602 rows. Days without crime are kept as zeros.
- **Target:** `high_crime_day` = 1 when the day's crime count is above the area's own 75th percentile. The percentile uses 2021 and 2022 only, and never data after the training window of the fold being scored.
- **Second target:** the crime count itself, with an 80% interval.

## Data

| Source | Content |
|---|---|
| Chicago Data Portal, `ijzp-q8t2` | 1,210,172 reported crimes, 2021 to 2025 |
| NOAA GHCN-Daily, station `USW00094846` | Daily weather at O'Hare, used for the whole city |
| Chicago Data Portal | Community area boundaries |

The raw files are frozen. `data/snapshot.json` stores their SHA-256 checksums, and the pipeline stops if a file changes. Cleaning drops 113 rows without a community area and nothing else.

## Two forecast horizons

The city publishes crime data "minus the most recent seven days". A model that uses yesterday's count therefore cannot run in practice. Every model is built twice:

| Horizon | Newest crime data used | Purpose |
|---|---|---|
| 8 days | 8 days before the predicted day | Deployable. This is the served model. |
| 1 day | The day before | Comparison with the original project only |

Same-day weather is an input at both horizons. For a real forecast it would have to come from a weather forecast, so the results assume a perfect one. Two checks show what that is worth: the ablation removes the weather features, and `weather_check.json` scores the served model with the seasonal average in place of the recorded weather.

## Features

All features come from one function, `build_features()` in [`src/features/build.py`](../src/features/build.py). Training, evaluation and the app's what-if page all call it.

| Group | Content |
|---|---|
| history | Lags, 7/28/90-day means, exponentially weighted mean, same-weekday mean, 28-day deviation, trends |
| relative | The area's threshold, history relative to the threshold, and `P(Poisson(mean) > threshold)` |
| calendar | Weekday, cyclical day of week and year, 1st and last day of the month, holidays |
| weather | Temperature, range, anomaly against the training climatology, rain, snow, wind, extreme flags |
| spatial | Recent crime in neighboring areas, citywide trend |
| mix | Recent share of violent, property and drug crime |
| encoding | The area's mean count, high-crime rate and dispersion in the training window |

**How leakage is prevented**

- History features end at `date - horizon`.
- Thresholds, area encodings and the climatology sit in `FoldState`, which is fitted on the training window of each fold only. A training row contributes to its own area's encoding, but only as one of several hundred days.
- Tests replace all unpublished days with absurd values and check that no feature changes. They also check that the last published day does change the features, so the test cannot pass by accident ([`tests/test_leakage.py`](../tests/test_leakage.py)).
- Arrest-based features are left out. Arrests are recorded after the crime, so past values may not have been known on the prediction day.

## Models

| Model | Role |
|---|---|
| Constant rate | Floor |
| Poisson formula | `P(Poisson(28-day mean) > threshold)`. No training. The baseline that machine learning must beat |
| Logistic regression | Linear reference |
| Original Random Forest | The project's previous model with its original 30 features and settings |
| LightGBM, XGBoost, CatBoost | Boosted trees, tuned |
| LightGBM count model | Predicts the count, then `P(count > threshold)` under a negative binomial distribution |
| GRU | Recurrent network over the last 28 published days, with an area embedding |

## Validation

Splits follow time. Nothing is shuffled. At the 8-day horizon, the last 7 days before each scored window are also left out of training, because their crime records would not be published yet.

| Window | Trains on | Scores |
|---|---|---|
| 2022H1 | 2021 | January to June 2022 |
| 2022H2 | through June 2022 | July to December 2022 |
| 2023H1 | through 2022 | January to June 2023 |
| 2023H2 | through June 2023 | July to December 2023 |
| Test | through 2023 | 2024 and 2025 |

1. **Tune.** Optuna runs up to 30 trials per boosted model on the four validation windows at the 8-day horizon.
2. **Calibrate.** A two-parameter logistic correction is fitted on out-of-fold predictions.
3. **Select.** A model qualifies when one threshold keeps the recall of both classes at 0.30 or more in every window. Among those, the highest mean PR-AUC wins. The choice is written to `artifacts/selection.json` before any test row is scored.
4. **Test.** Every model is refitted on 2021 to 2023 and scored on 2024 and 2025.

The recall rule exists because the original project selected on F1 alone. That picked a logistic regression which then called 99.9% of test days "high".

**The test years are not fully untouched.** The original project had already reported results on 2024 and 2025. The new features were designed on 2023 data only, but the general behavior of the test years was known.

## Success rule

Fixed before training: test PR-AUC at least 0.02 above the original Random Forest, with a 95% interval above zero. The interval comes from a paired bootstrap that resamples whole weeks, because areas on the same day and days in the same week are not independent. The same comparison with the Poisson formula is always reported.

## Metrics

- **Ranking:** PR-AUC (main), ROC-AUC, lift in the top 10%
- **Decisions:** F1, MCC, precision, recall of both classes
- **Probabilities:** Brier score, log loss, expected calibration error
- **Counts:** MAE, RMSE, R², Poisson deviance, WAPE. MAPE is undefined on the 4.4% of area-days with zero crimes
- **Cost:** training time, and time to score all areas for one day

Daily counts are random even when the true rate is known. `gate.json` therefore includes a simulated noise reference: the score of the count model on days drawn from its own predicted distribution. It is not an upper bound. The measured test ROC-AUC (0.676) is slightly above it (0.664).

## Explanation, errors and spatial analysis

- **SHAP:** exact TreeSHAP values computed by the model libraries themselves, plus permutation importance on the test years.
- **Ablation:** feature groups added one at a time and removed one at a time, with one fixed LightGBM configuration.
- **Errors:** by area, month, weekday, season, volume, year and 1st of the month.
- **Count intervals:** split-conformal. The width comes from out-of-fold errors, and coverage is checked on the test years.
- **Agreement:** rank correlation between the six trained models, and the score of their average, compared with the served model by the same paired bootstrap.
- **One cutoff per area:** set on the validation rows, so that every area is flagged as often as the whole city is, then scored on the test years.
- **Ageing:** scores per quarter of the test years, without retraining.
- **Space:** Moran's I and LISA with permutation tests on shared borders, and k-means on the shape of each area's monthly series.

## Reproducing the original result

The `baseline` stage rebuilds the original Random Forest from the raw files and compares it with the published numbers. It stops the pipeline when they differ by more than 0.005.

| | Published | Rebuilt |
|---|---|---|
| Rows | 138,446 | 138,446 |
| Test ROC-AUC | 0.589 | 0.589 |
| Test F1 | 0.425 | 0.425 |

## Weather analysis

Notebooks 05 and 06 test the association between weather and crime. The `insights` stage adds the effect with the season removed:

1. Daily citywide counts become percent of the average day, in total and per category.
2. Both the counts and the weather measure are regressed on the year and month, the weekday and the 1st of the month. Only the differences between days of the same month are left.
3. The slope between the two remainders is the adjusted effect. The same slope without step 2 is the raw effect.
4. The 95% interval resamples whole weeks.

The same steps give the effect for each of the 77 areas. Holidays are measured as the remainder after step 2 on the holiday itself, not on the day when offices close for it.

All of it describes association, not cause. The daily weather comes from one station, so all areas share the same reading.
