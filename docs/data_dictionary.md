# Data dictionary

One row = one community area on one date, unless stated otherwise. Community areas are Chicago's 77 official areas.

## Local data files (not in Git)

| File | Rows | Written by | Content |
|---|---|---|---|
| `data/raw/crime/crime_raw_2021_2025.parquet` | 1,210,172 | `src.cli download` | One row per reported crime |
| `data/raw/weather/weather_raw_2021_2025.parquet` | 1,826 | `src.cli download` | One row per day |
| `data/raw/geo/community_areas.geojson` | 77 | `src.cli download` | Area boundaries |
| `data/interim/crime_cleaned.parquet` | 1,210,059 | stage `clean` | One row per reported crime, typed and checked |
| `data/processed/daily.parquet` | 140,602 | stage `clean` | Daily counts, including days with zero crimes |
| `data/processed/weather.parquet` | 1,826 | stage `clean` | `date`, `TMAX`, `TMIN`, `PRCP`, `SNOW`, `AWND` |
| `data/processed/oof_h{1,8}.parquet` | | stage `benchmark` | Validation predictions of every model |
| `data/processed/test_h{1,8}.parquet` | | stage `benchmark` | Test predictions of every model |

`data/snapshot.json` is in Git. It holds the size, date and SHA-256 checksum of the three raw files.

Notebooks 03, 05 and 06 also write `crime_daily`, `weather_cleaned` and `crime_weather_daily` to `data/interim/`. The pipeline does not read them.

## Daily counts (`daily.parquet`)

| Column | Description |
|---|---|
| `community_area`, `date` | Key |
| `crime_count` | All reported crimes |
| `violent_crime_count`, `property_crime_count`, `drug_crime_count` | Counts per category. The mapping is `CRIME_CATEGORY_MAP` in `src/features/spatial_features.py` |
| `unique_crime_types`, `arrest_rate`, `domestic_rate` | Descriptive only. Never used as model inputs |

## Target

| Name | Description |
|---|---|
| `threshold` | The area's 75th percentile of daily counts, from training days up to 2022-12-31 at the latest |
| `high_crime_day` | 1 when `crime_count > threshold`, else 0. Built for this project. It is not a city classification |

## Model features

`h` is the forecast horizon, 1 or 8 days. "Published" means dated `h` or more days before the predicted day.

### history

| Feature | Description |
|---|---|
| `lag_first` | Count on the newest published day |
| `lag_weekday` | Count on the newest published same weekday |
| `roll_7`, `roll_28`, `roll_90` | Mean over the last 7, 28 and 90 published days |
| `std_28` | Standard deviation over the last 28 published days |
| `ewm` | Exponentially weighted mean, half-life 30 days |
| `weekday_mean` | Mean of the last 4 published same weekdays |
| `trend_7_28`, `trend_28_90` | Ratio of the shorter mean to the longer mean, 1 added to both |

### relative

| Feature | Description |
|---|---|
| `threshold` | See above |
| `rel_roll_7`, `rel_roll_28`, `rel_roll_90`, `rel_ewm`, `rel_weekday_mean` | `(mean - threshold) / sqrt(threshold + 1)` |
| `pois_28`, `pois_90` | `P(Poisson(roll) > threshold)`. `pois_28` alone is the no-ML baseline |

### calendar

`dow` (0 = Monday), `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`, `is_weekend`, `day_of_month`, `is_month_start`, `is_month_end`, `is_holiday` (US federal), `near_holiday` (holiday, or one day before or after).

### weather

| Feature | Description |
|---|---|
| `avg_temp`, `temp_range` | `(TMAX + TMIN) / 2` and `TMAX - TMIN`, °F |
| `temp_anomaly` | `avg_temp` minus the usual temperature for that day of the year, learned from training days |
| `PRCP`, `SNOW`, `AWND` | Rain and snow in inches, wind in mph |
| `is_heavy_rain`, `is_heavy_snow`, `is_extreme_heat`, `is_extreme_cold` | Fixed limits in `src/features/weather_features.py` |

### spatial

| Feature | Description |
|---|---|
| `neighbor_roll_7`, `neighbor_roll_28` | Mean of `roll_7` and `roll_28` over areas that share a border |
| `neighbor_trend` | Ratio of the two |
| `city_trend_7_90`, `city_trend_28_90` | Citywide 7-day and 28-day mean divided by the 90-day mean |

### mix

`violent_share`, `property_share`, `drug_share`: share of each category over the last 28 published days.

### encoding

| Feature | Description |
|---|---|
| `area_rate` | The area's share of high-crime days in the training window, smoothed toward the city average |
| `area_mean` | The area's mean daily count in the training window |
| `area_dispersion` | Variance divided by mean in the training window |

### anomaly (candidate, tested in the ablation)

| Feature | Description |
|---|---|
| `anomaly_days` | Days in the last 28 that lie more than 4 robust deviations from the trailing 90-day median |
| `anomaly_peak` | Largest such deviation in the last 28 days |

### Not used, and why

| Column | Reason |
|---|---|
| Same-day counts | They define the target |
| Arrest and domestic rates | Arrests are recorded later, so their value on the prediction day is unknown |
| `community_area` as a number | Its order has no meaning. The encodings and thresholds carry the useful part. Only the GRU learns an area embedding |
| `year` | A tree cannot extrapolate to a year it has not seen |

## Result files (`artifacts/`, in Git)

The app reads only these files and `models/served_model.joblib`. The required columns of every file are listed in `CONTRACT` in [`src/artifacts.py`](../src/artifacts.py), and `python -m src.cli run --stage finalize` checks them.

| Files | Content |
|---|---|
| `meta.json`, `baseline.json`, `selection.json`, `gate.json` | Version, reproduction check, model choice, success rule |
| `benchmark.parquet`, `count_benchmark.parquet`, `curves.parquet` | Scores and curves of all models |
| `tuning.json`, `tuning_trials.parquet`, `ablation.parquet` | Search history, parameter importance, ablation |
| `threshold_counts`, `segments`, `month_weekday`, `residual_*`, `daily_forecast`, `intervals.json` | Error analysis |
| `shap_global`, `shap_sample`, `shap_rows` | Explanations of the served model |
| `weather_effects.json`, `weather_areas` | Effect of weather on crime with and without the season, per area, extreme days, holidays |
| `ageing`, `model_checks.json` | Scores per quarter, agreement and average of the models, one cutoff per area |
| `weather_check.json` | Test scores with recorded weather and with the seasonal average |
| `kpis.json` | One table per query in `sql/`: trend, offences, outcomes, places, hours, months, area profiles, center of crime |
| `data_quality.json`, `drift`, `split_summary`, `feature_sample`, `correlation`, `projection`, `pca.json` | Exploration |
| `areas`, `area_monthly`, `spatial.json`, `community_areas.geojson` | Spatial analysis |
| `history`, `weather`, `adjacency.json` | Inputs for the what-if page |

## Notebook output (`outputs/`)

Figures and tables of the weather analysis come from notebook 06. `figures/modeling`, `figures/final` and the model tables come from the original project's modeling notebooks, which the pipeline has replaced. They are kept as a record of the original results and are not updated.
