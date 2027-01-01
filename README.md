# Spatial-Temporal Crime Trajectory Analytics 
# (👮🚓🚨) (❄️🌨️☁️🌥️⛅🌤️☀️🌦️🌧️🌩️⛈️🌪️)

## What this project does 🔎

Analyzes 1.2 million reported crimes in Chicago (2021-2025) with NOAA weather data, by community area and day. It answers three questions:
- How does crime vary across space and time?
- How is it associated with weather?
- Can history predict an area's unusually busy days (`high_crime_day`: more crimes than the area's own 75th percentile)?

It contains a tested pipeline, a benchmark of nine models, and **[a live site](https://chicago-crime-weather.streamlit.app/)** that tells the results as a detective's case file, with what-if predictions.

### **Key results** 📌

Predictions 8 days ahead, tested on 2024 and 2025:

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| **New model** (LightGBM count model) | **0.455** | **0.676** |
| Poisson formula, no machine learning | 0.424 | 0.650 |
| This project's original Random Forest | 0.377 | 0.605 |
| Constant rate | 0.278 | 0.500 |

- **The gain over the original model is +0.078 PR-AUC** (95% interval 0.069 to 0.086). More than half of it comes from one insight, not from a bigger model: the original model never saw the threshold it was asked to predict.
- **The forecast could run in practice.** The city publishes data about a week late, so the model uses nothing newer than 8 days.
- **Weather helps only a little.** An earlier version of this README said that weather does the work and the calendar does not. With better features, the calendar matters at least as much: removing it costs about three times as much PR-AUC as removing the weather, and about the same ROC-AUC. Knowing only the seasonal average instead of the day's weather lowers the test PR-AUC from 0.455 to 0.447. Temperature and citywide crime still correlate at Spearman 0.552.
- **Warm days bring more crime, also within the same month:** +4.4% for every 10 °F (95% interval 3.9 to 4.9). For one area that is 0.4 crimes a day, while its count swings by 3 from day to day. This is why weather is clear citywide and weak in a forecast.
- **Crime peaked in 2023** (263,409 reports) and fell to 237,629 in 2025. Fraud reports are 141% higher on the 1st of the month, which is probably a recording habit. All 12 busiest days of the five years fall on a 1st.
- **It is not reliable for single days.** 63% of flagged days turn out normal, and within one area the average ROC-AUC is only 0.60.

⚠️ The data shows reported crime, which also reflects where police patrol. Do not use the predictions to direct policing or to judge areas or people. See the [model card](docs/model_card.md).

📕 Full results: [`docs/findings.md`](docs/findings.md).

  Methodology: [`docs/methodology.md`](docs/methodology.md).

  Use and retrain the models: [`docs/modeling.md`](docs/modeling.md).

  Intended use: [`docs/model_card.md`](docs/model_card.md).

  Column definitions: [`docs/data_dictionary.md`](docs/data_dictionary.md).

  Known limitations: [`docs/limitations.md`](docs/limitations.md).

## Run the app 🚀

Tested with Python 3.12 on Windows and Linux. The results and the model are in the repository, so no download or training is needed.

```bash
git clone https://github.com/Tarankit-Baraik/Spatial-Temporal-Crime-Trajectory-Analytics.git
cd Spatial-Temporal-Crime-Trajectory-Analytics
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/Home.py
```

| Page | Shows |
|---|---|
| Overview | 3D map of crime per month, evidence board, main results, limits of use |
| Data quality | Raw against cleaned data, missing values, outliers, drift |
| Crime patterns | Trend, offences, arrests, places, hours, months, 1st of the month, holidays |
| Weather | Effect of temperature, rain and snow with and without the season, by area, and the quietest days |
| Map and areas | Maps, hot spots, a file for each area, trajectories, movement of the center of crime |
| Distributions | Every feature by split, season and area, correlations, PCA and t-SNE |
| Model line-up | All models, agreement between them, curves, ablation, tuning history, count forecast |
| Wrong calls | Decision threshold slider, errors by area and season, one cutoff per area, ageing, residuals |
| Explanations | SHAP values overall and for single predictions |
| What if | Live prediction for any area and day, with your own weather and crime level |
| Method and limits | The steps of the project, the rebuilt original model, file checksums, all documents |

## Rebuild everything 🔁

```bash
pip install -r requirements-train.txt
python -m src.cli download        # crime, weather and boundaries, no account needed
python -m src.cli run             # all stages; 21 minutes on an 8-core laptop, longer when it is busy
pytest                            # tests on synthetic data, no download needed
```

The city revises old records, so a new download will probably not match the frozen snapshot. [`data/README.md`](data/README.md) explains what to do.

`python -m src.cli run --fast` runs the whole pipeline on synthetic data in about a minute.

## How it works ⚙️

```
raw data ─► clean ─► features ─► tune ─► benchmark ─► ablation, errors, SHAP, insights ─► artifacts/ ─► app
```

- **No future data in the features.** One function builds them for training and for the app. Tests replace all unpublished days with absurd values and check that nothing changes.
- **Validation follows time.** Four expanding windows in 2022 and 2023 choose the model. The test years are scored afterwards.
- **The rules were fixed first.** A model must keep the recall of both classes at 0.30 or more. This rule exists because the original selection picked a model that called 99.9% of days "high".
- **The app only reads files.** It does not clean data or train.

## Repository structure 🗂️

```
├── config.yaml          # paths, dates, features, search spaces, rules
├── src/
│   ├── data/            # download, checksums, data quality
│   ├── preprocessing/   # cleaning
│   ├── features/        # feature table
│   ├── models/          # splits, models, tuning, training, prediction
│   ├── evaluation/      # metrics, intervals, ablation, errors, SHAP, spatial, insights
│   ├── pipeline.py      # the stages
│   └── cli.py           # commands
├── sql/                 # DuckDB queries for the summary figures
├── artifacts/           # results the app reads
├── models/              # the served model
├── app/                 # Streamlit site: Home.py (menu and theme), views/ (pages), assets/ (styles, map, board), static/ (textures)
├── tests/               # leakage, metrics, pipeline and app tests
├── notebooks/           # 01-06: data quality, cleaning, exploration, weather statistics
├── outputs/             # notebook figures and tables
└── docs/
```

Notebooks 07-10 trained the original models. The pipeline replaces them and reproduces their Random Forest (test ROC-AUC 0.589, F1 0.425).

## Data source 📚

- **Crime**: [Chicago Data Portal - Crimes 2001-Present](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2), Socrata dataset `ijzp-q8t2`, queried for 2021-2025 only. No authentication required. Reported/police-recorded incidents, block-level location.
- **Weather**: NOAA GHCN-Daily, station `USW00094846` (Chicago O'Hare), 2021-2025. No authentication required. TMAX, TMIN, PRCP, SNOW, AWND.
- **Boundaries**: Chicago Data Portal, community areas.

## License

[MIT](LICENSE) for the code. The data belongs to its publishers.
