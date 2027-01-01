# Limitations

## Data

- **Reported crime is not all crime.** The data shows what people report and what police record. Where police patrol more, more is recorded. The model learns that pattern too.
- **Records change.** The city reclassifies and corrects old cases. The results belong to the frozen snapshot in `data/snapshot.json`.
- **Dates are sometimes uncertain.** Reports pile up on the 1st of the month and at midnight. Both are probably recording habits. Outlier days were kept, because they are real records.
- **One weather station stands for the whole city.** Every area gets the O'Hare reading.
- **Counts are not rates.** There is no population or visitor data, so areas should not be compared as safer or more dangerous.

## Target

- **`high_crime_day` was built for this project.** It is not a city classification. It means busy for that area, compared with its own 2021 and 2022 days.
- **The threshold period is unusual.** 2021 and 2022 were pandemic and recovery years. This is one reason why the share of high-crime days moves between 16% and 32% per year.
- **Ties matter in quiet areas.** With a threshold of 3 crimes, one single record decides whether a day is high.

## Evaluation

- **The test years are not fully untouched.** The original project had already reported results on 2024 and 2025. The new features were designed on 2023 data, and the model was chosen before the test years were scored. Truly new data would be a stronger test.
- **The models are nearly tied.** The six best differ by less than 0.004 PR-AUC on the test years. Another data snapshot could change the order.
- **The recall rule decided close calls.** At 8 days, logistic regression had a validation PR-AUC 0.0005 above the served model, but its worst class recall was 0.297, just under the 0.30 limit fixed in advance.
- **Validation F1, MCC, precision and recall are slightly optimistic.** The cutoff was chosen on the same out-of-fold rows. Test values are not affected.
- **Validation scores favor the tuned models slightly.** The boosted models were tuned on the same four windows that rank all models. The test years were not used for tuning.
- **Part of the score comes from telling areas apart.** Within one area the average ROC-AUC is 0.60, not 0.68.

## Model

- **Not reliable for single days.** 63% of flagged days turn out normal.
- **One cutoff for all areas.** Some areas are flagged almost always, others almost never. The probability is more useful than the flag.
- **It lags when crime levels shift.** Its probabilities were too high in all eight quarters of the test years, and slightly more in 2025, when crime fell. It has not been retrained since December 2023, and there is no automatic retraining or monitoring.
- **Weather is assumed to be known.** Training and testing use the recorded weather of the predicted day. A real forecast would be less accurate. With only the seasonal average, the test PR-AUC is 0.447 instead of 0.455, so the loss should stay below 0.01.
- **The weather effect is an association.** Comparing days of the same month removes the season, the weekday and the 1st of the month. Events, school days and police staffing are not in the data.
- **Holiday figures rest on five days each.** Read the range, not only the average.
- **Associations, not causes.** SHAP values, the ablation and the what-if page describe how the model reacts. They do not show what would happen in the city.

## Engineering

- **The app is not live.** It shows precomputed results of the frozen snapshot.
- **The model file is a joblib file.** Loading one can run code. Load only the file from this repository.
- **Tuning is small:** up to 30 trials per model, at the 8-day horizon only. The 1-day models reuse those settings.
- **A training run can stall on Windows.** One run froze inside PyTorch's threading during GRU training. The GRU now uses one thread, which avoids that code. An earlier test run stalled during tuning. Its cause was not found. It did not come back in 12 repeated test runs and two full runs on the real data. If a stage uses no CPU for minutes, stop it and rerun that stage with `--stage`.

## Not covered

- Single incidents, streets or times of day as a prediction target.
- Rates per resident, demographic data and fairness between groups. The data has no such fields.
- Data after 2025.
