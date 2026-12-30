# Data

- `raw/` — untouched source pulls (crime, weather). Git-ignored. Immutable once saved.
- `interim/` — cleaned/intermediate Parquet (crime_cleaned, crime_daily, weather_cleaned, crime_weather_daily).
- `processed/` — final modeling dataset + feature metadata.

Never edit `raw/` in place. Every transform reproducible from `raw/` via `src/`.
