# Modeling

How to use, retrain and check the models. Why this model was chosen: [`methodology.md`](methodology.md). What it found: [`findings.md`](findings.md). Intended use and limits: [`model_card.md`](model_card.md).

## The served model

`models/served_model.joblib` holds everything one prediction needs:

| Part | Content |
|---|---|
| Model | LightGBM with a Poisson objective. It predicts the number of crimes |
| Probability | `P(count > area threshold)` under a negative binomial distribution, then a two-parameter calibration |
| Cutoff | 0.293 on the calibrated probability |
| Interval | Split-conformal quantile for the 80% count interval |
| State | Area thresholds, area encodings and the temperature climatology from the training window |

It was trained on data through 2023-12-24 and predicts 8 days ahead.

## Predict

```python
import pandas as pd
from src.artifacts import load
from src.models.predict import feature_row, load_bundle, predict_row

adjacency = load("adjacency.json")
adjacency = pd.DataFrame(adjacency["matrix"], index=adjacency["areas"], columns=adjacency["areas"])

model = load_bundle()
row = feature_row(model, load("history.parquet"), load("weather.parquet"), adjacency, area=25, date="2026-01-08")
result = predict_row(model, row)
print(result["probability"], result["expected_count"], result["interval"])
```

This needs only the files in Git. The date can be at most 8 days after the last recorded day. Days without recorded weather use the seasonal average.

## Retrain

```bash
pip install -r requirements-train.txt
python -m src.cli download                      # raw data, only if missing
python -m src.cli run                           # everything
python -m src.cli run --stage benchmark         # one stage, repeatable
```

| Stage | Does | Measured time |
|---|---|---|
| `clean` | Cleans the raw files, builds daily counts | |
| `baseline` | Rebuilds the original model and compares it with the published result | |
| `explore` | Data quality, drift, SQL figures, spatial analysis | 62 s |
| `tune` | Optuna search for four models | 735 s |
| `benchmark` | Cross-validation, selection, test scores, served model | 1,718 s |
| `ablation` | Adds and removes feature groups | 323 s |
| `diagnose` | Error analysis and SHAP values | 13 s |
| `finalize` | Version information and checks of all result files | under 1 s |

Times are from an 8-core laptop that was busy with other work. The benchmark took 303 s when the machine was less busy and the GRU used four threads. `clean` and `baseline` were not timed.

Settings are in `config.yaml`: dates, features, search spaces, gates, seeds. Two benchmark runs with the same data and seed gave identical scores.

## Tuned settings

| Model | Main settings |
|---|---|
| LightGBM | 158 trees, learning rate 0.011, 32 leaves, 320 rows per leaf |
| XGBoost | 345 trees, learning rate 0.027, depth 3 |
| CatBoost | 503 trees, learning rate 0.021, depth 4 |
| LightGBM count model | 151 trees, learning rate 0.068, 9 leaves, 259 rows per leaf |

The full search history is in `artifacts/tuning_trials.parquet` and on the app's benchmark page.

## Validation scores at 8 days

| Model | Mean PR-AUC | Worst class recall | Qualifies (0.30 or more) |
|---|---|---|---|
| Logistic regression | 0.4490 | 0.297 | no |
| CatBoost | 0.4487 | 0.286 | no |
| **LightGBM count model** | **0.4485** | **0.304** | **yes, selected** |
| XGBoost | 0.4462 | 0.301 | yes |
| LightGBM | 0.4456 | 0.289 | no |
| GRU | 0.4235 | 0.301 | yes |
| Poisson formula | 0.4211 | 0.303 | yes |
| Original Random Forest | 0.3942 | 0.206 | no |
| Constant rate | 0.3133 | 0.000 | no |

## Add a feature or a model

- **Feature:** compute it in `build_features()`, or in `FoldState` if it learns from training data. Add its name to a group in `config.yaml`. `tests/test_leakage.py` then checks it automatically.
- **Model:** add a branch to `fit()` in `src/models/zoo.py` and its name to `MODELS`. It joins the benchmark under the same rules.
