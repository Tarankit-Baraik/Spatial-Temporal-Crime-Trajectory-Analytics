# Findings

Model results are for the 8-day horizon and the test years 2024 and 2025, unless stated otherwise. They come from the files in `artifacts/`. Methods are in [`methodology.md`](methodology.md), limits in [`limitations.md`](limitations.md).

## Summary

1. The new model ranks high-crime days better than the original one: PR-AUC 0.455 against 0.377, ROC-AUC 0.676 against 0.605.
2. More than half of that gain needs no machine learning. A one-line Poisson formula reaches PR-AUC 0.424. Machine learning adds 0.031 on top.
3. The main fix was to show the model each area's own threshold. The original model never saw it.
4. The original claim that weather, not the calendar, drives prediction does not hold. Weather helps a little. The calendar helps about three times as much in PR-AUC and about the same in ROC-AUC.
5. The model is not reliable enough to act on single days. At its operating point, 63% of flagged days turn out normal.
6. Temperature is linked to crime beyond the season: +4.4% for every 10 °F within the same month. For one area this is small next to the ordinary daily swing.

## 1. Can high-crime days be predicted?

Partly. Every trained model beats the original one, and the best six are nearly tied.

| Model | PR-AUC | ROC-AUC | Brier score |
|---|---|---|---|
| CatBoost | 0.458 | 0.680 | 0.187 |
| XGBoost | 0.458 | 0.680 | 0.187 |
| Logistic regression | 0.456 | 0.680 | 0.186 |
| GRU | 0.455 | 0.680 | 0.187 |
| **LightGBM count model (served)** | **0.455** | **0.676** | **0.186** |
| LightGBM | 0.455 | 0.677 | 0.189 |
| Poisson formula, no training | 0.424 | 0.650 | 0.189 |
| Original Random Forest | 0.377 | 0.605 | 0.200 |
| Constant rate | 0.278 | 0.500 | 0.202 |

The served model was chosen on 2022 and 2023, before the test years were scored. CatBoost scores 0.003 higher on the test years. Switching now would mean choosing on test data, so the choice stands.

| Served model compared with | PR-AUC difference | 95% interval |
|---|---|---|
| Original Random Forest | +0.078 | 0.069 to 0.086 |
| Poisson formula | +0.031 | 0.026 to 0.037 |

The success rule, fixed before training, asked for at least +0.02 over the original model with the interval above zero. It passed.

**The Random Forest here is a stronger version than the published one.** It has the original features and settings, but trains through 2023 like every other model. The published model trained through 2022 only and scored ROC-AUC 0.589 and PR-AUC 0.368.

**What the scores mean in practice.** With the chosen cutoff, the model finds 70% of high-crime days, and 37% of the days it flags are high-crime days. The base rate is 28%. The top 10% of scores contain twice as many high-crime days as average.

**The six trained models see the same thing.** Their rankings of the test days correlate at Spearman 0.93 to 0.99. Averaging all six gives PR-AUC 0.460, which is 0.005 above the served model (95% interval 0.003 to 0.007). The average is not served: the gain is small, it needs six models, and it has no exact explanation. Better data would help more than another algorithm.

## 2. How much of the score comes from telling areas apart?

A good part. Some areas have far more high-crime days than others, and the overall score rewards knowing that.

| Model | Average ROC-AUC within one area |
|---|---|
| Logistic regression, the best here | 0.616 |
| LightGBM count model (served) | 0.604 |
| Original Random Forest | 0.586 |
| Poisson formula | 0.570 |

The served model does best in Near North Side (0.79). In Montclare, Hegewisch, North Park and Beverly it does no better than chance.

## 3. Does the publishing delay hurt?

Little. The city publishes data about a week late, so a real forecast must look 8 days ahead. The LightGBM count model has PR-AUC 0.462 at 1 day and 0.455 at 8 days.

At 1 day, the selection rule picks logistic regression (PR-AUC 0.464).

## 4. Which features matter?

Validation PR-AUC of LightGBM with fixed settings, groups added in this order:

| Features | PR-AUC | Change when the group is removed from the full set (95% interval) |
|---|---|---|
| history | 0.372 | 0.000 (-0.001 to 0.002) |
| + relative to the area's threshold | 0.416 | -0.004 (-0.009 to 0.001) |
| + calendar | 0.430 | **-0.013** (-0.019 to -0.008) |
| + weather | 0.440 | **-0.004** (-0.007 to -0.001) |
| + spatial | 0.440 | **-0.003** (-0.004 to -0.001) |
| + crime mix | 0.441 | **-0.003** (-0.005 to -0.002) |
| + area encoding | 0.446 | **-0.003** (-0.004 to -0.001) |

The PR-AUC column averages four validation windows. The last column pools them, so the two do not add up exactly. Bold marks intervals that exclude zero.

- **Threshold-relative features are the largest gain when added**, +0.044. Removing them later costs less, because other features then carry part of the same information. ROC-AUC still falls by 0.014, the largest drop of any group.
- **Raw history is replaceable** once the relative features are present.
- **An anomaly flag did not help** (-0.001, interval -0.002 to 0.000), so it is not in the model.

SHAP values of the served model describe the expected count. The exponentially weighted mean, the 28-day and 90-day means and the area's average dominate. Temperature is the strongest weather input.

## 5. Does weather improve predictions?

Slightly. Without weather features, validation PR-AUC falls by 0.004 and ROC-AUC by 0.006.

All scores use the recorded weather of the predicted day, which nobody knows 8 days ahead. The second row shows the served model on the test years with only the seasonal average of the training years:

| Weather input | PR-AUC | ROC-AUC |
|---|---|---|
| Recorded on the day | 0.455 | 0.676 |
| Seasonal average | 0.447 | 0.668 |

The difference is -0.008 PR-AUC (95% interval -0.010 to -0.005). A real forecast should fall between the two rows. Even without any knowledge of the day's weather, the model stays above the Poisson formula (0.424).

The original project concluded that weather does the work and the calendar adds almost nothing. That comparison used a model without threshold-relative features, and calendar features without the 1st of the month. With both in place, removing the calendar costs 0.013 PR-AUC and 0.006 ROC-AUC. Removing the weather costs 0.004 and 0.006.

## 6. Where does the model fail?

- **One cutoff does not fit all areas.** It flags more than 80% of normal days in 17 areas, and misses more than 80% of high-crime days in 13 others. Read the probability, not the yes or no.
- **One cutoff per area is fairer but less accurate.** Areas with more than 80% false alarms fall from 17 to 12, and areas with more than 80% missed days from 13 to 5. F1 falls from 0.487 to 0.468 and MCC from 0.222 to 0.188. The site keeps one cutoff.
- **Its ranking does not age, its probabilities do.** Without retraining, ROC-AUC stays between 0.65 and 0.67 in all eight quarters of the test years. The average probability is too high in all eight, by 4 points on average. A running version should be recalibrated.
- **It follows the season.** The false alarm rate is 64% in summer and 27% in winter. The miss rate is 17% in summer and 51% in winter.
- **It overestimates 2025.** The average predicted probability is 29%, and 24% of days were high-crime days. Reported crime fell that year. In 2024 it was 35% against 31%.
- **Busy areas are easier.** ROC-AUC is 0.73 in the busiest third of areas and 0.62 in the quietest third.
- **The 1st of the month is flagged too often.** The false alarm rate is 83% there and 44% on other days.

## 7. How good is the count forecast?

The served model misses by 2.44 crimes per area and day on average, where the mean is 8.8. That is 2.8% better than the 28-day average (2.51). R² is 0.82, but most of that comes from differences between areas: the 28-day average alone reaches 0.80.

The 80% intervals contain 81.8% of the actual counts, and between 80.6% and 83.6% in quiet, medium and busy areas.

## 8. When does crime peak?

| Year | Reported crimes | Change | High-crime days |
|---|---|---|---|
| 2021 | 209,688 | | 15.7% |
| 2022 | 240,110 | +14.5% | 25.2% |
| 2023 | 263,409 | +9.7% | 32.4% |
| 2024 | 259,223 | -1.6% | 31.1% |
| 2025 | 237,629 | -8.3% | 24.5% |

**The 1st of the month stands out.** Fraud reports are 141% higher than on other days, other crimes 48%, violent crime 12% and property crime 9%. Drug crime is 4% lower. A likely reason is that unknown dates are entered as the 1st. The data cannot confirm it. The model uses the pattern, but it should not be read as more crime on that day. All 12 busiest days of the five years fall on a 1st. By chance it would be fewer than one.

**Holidays differ.** Compared with an ordinary day of the same month and weekday, and with the 1st of the month taken into account, New Year's Day has 33% more reports, Thanksgiving 23% fewer and Christmas 20% fewer. Independence Day has 7% more, but at least one of its five years was no busier than an ordinary day. Each holiday has only five days of data.

## 9. What crime types dominate?

Property 47.2%, violent 31.2%, other 12.2%, fraud 7.0%, drug 2.4% of 1,210,059 crimes.

An earlier version of this document listed 40.7% violent and 34.8% property from notebook 04. Those numbers appear in no notebook output. Notebook 04 itself shows the shares above, so the open question is closed.

**Offences moved in different directions** from 2021 to 2025. Among the 15 most common, motor vehicle theft rose most (+63%), then criminal trespass (+56%), burglary (+46%), narcotics (+37%) and theft (+35%). Weapons violations fell 39% and robbery 27%.

**Most reports do not lead to an arrest.** An arrest is recorded for 16.1% of the 2025 reports and 12.7% of those from 2021. Arrests can still be added to recent cases.

**The top three kinds of place hold 60% of all reports:** streets 27.2%, apartments 19.5% and residences 12.8%.

## 10. Where is crime concentrated, and how is it moving?

- **Largest totals:** Austin (61,512), Near North Side (52,854), Near West Side (48,228), South Shore (41,258), Loop (40,397). Ten of 77 areas hold 34% of all reported crime. Austin and Near North Side rank first and second every year. The Loop rose from outside the top five in 2021 to fourth since 2023.
- **Neighbors resemble each other.** Moran's I is 0.30 for the crime level and 0.36 for the change since 2021 (both p = 0.001).
- **Growth sits downtown and along the near south lakefront:** Kenwood +54%, Loop +53%, Hyde Park +48%, Near West Side +48% from 2021 to 2025. Archer Heights grew most (+62%), from a small base.
- **Many west and far south areas grew least or fell.** West Garfield Park and Burnside both dropped 24%.
- **Two trajectory groups:** 37 areas roughly flat (+1%) and 40 areas that grew (+24%). The split is weak (silhouette 0.20), so treat it as a gradient and not as two types of area.

- **The center of crime barely moved.** The average position of all reports shifted 0.38 miles north by 2024 and then back to 0.27 miles, in a city 25 miles long.

These are raw counts, not rates per resident. Downtown areas have many visitors, and 2021 was still affected by the pandemic.

## 11. How does weather relate to crime?

All of this is association, not cause. The first part comes from the `insights` stage, the list below it from notebook 06.

**With the season removed.** Summer days are warm, but they also have long evenings and no school. The adjusted column compares only days of the same month and year, and also removes the weekday and the 1st of the month.

| Change in citywide crime | Season ignored | Same month compared (95% interval) |
|---|---|---|
| 10 °F warmer | +4.2% | **+4.4%** (3.9 to 4.9) |
| Rain | -3.2% | -2.9% (-3.6 to -2.1) |
| Snow | -16.1% | -5.7% (-7.6 to -3.8) |
| Heavy snow, 8 days | -33.5% | -17.2% (-23.1 to -11.8) |
| High of 90 °F or more | +10.0% | +3.1% (1.5 to 4.7) |
| Low of 20 °F or less | -18.5% | -8.4% (-10.8 to -6.1) |

- **The effect of temperature is not only the season.** It stays the same within a month. Violent crime reacts most (+5.8% for 10 °F). For drug crime the interval includes zero.
- **Half or more of the apparent effect of snow, heat and cold is the season.**
- **The rise stops near 70 °F.** Hotter days bring no further increase.
- **It is small for one area.** 10 °F moves an average area by 0.4 crimes a day, while its count swings by 3.0 anyway. The effect is above zero with 95% confidence in 65 of the 77 areas.
- **The quietest days were frozen.** On 10 of the 12 quietest days the temperature never rose above freezing.

From notebook 06:

- Temperature and citywide crime correlate at Spearman 0.552. In winter the value is 0.548, in summer 0.083 and not significant.
- Extreme cold has the strongest effect (rank-biserial -0.686), then extreme heat (+0.420).
- Violent crime is the most temperature-sensitive category (0.640).
- Within single areas the correlation averages 0.168. The citywide number does not describe a typical area.

A clear citywide association is compatible with the small gain in section 5. Recent crime and the time of year already carry most of what temperature says.
