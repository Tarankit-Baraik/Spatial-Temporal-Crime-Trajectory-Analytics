"""The original project's 30 model inputs, kept so its Random Forest stays a fair
reference point. Horizon 1 reproduces notebook 07 exactly. Larger horizons shift
the crime history by the same extra days every other model has to accept."""
import pandas as pd

from src.features.crime_lags import create_crime_lag_features
from src.features.temporal_features import create_date_features
from src.features.weather_features import create_weather_features

CALENDAR = ["year", "month", "day_of_week", "week_of_year", "quarter", "is_weekend"]
WEATHER = ["avg_temp", "temp_range", "PRCP", "SNOW", "AWND", "is_rain", "is_snow", "is_heavy_rain",
           "is_heavy_snow", "is_extreme_heat", "is_extreme_cold"]
HISTORY = [f"crime_count_lag_{k}" for k in (1, 3, 7, 14, 28)] + [f"crime_rolling_{k}" for k in (7, 14, 28)] + [
    "recent_7d_avg", "previous_7d_avg"]
SEASONS = ["Spring", "Summer", "Winter"]   # Fall is the dropped reference level
LEGACY_FEATURES = CALENDAR + WEATHER + HISTORY + [f"season_{s}" for s in SEASONS]


def legacy_table(daily: pd.DataFrame, weather: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """community_area, date, crime_count and the encoded features, warm-up rows removed."""
    x = create_crime_lag_features(
        daily[["community_area", "date", "crime_count", "violent_crime_count", "property_crime_count"]])
    if horizon > 1:
        x[HISTORY] = x.groupby("community_area")[HISTORY].shift(horizon - 1)
    x = x.merge(create_weather_features(weather), on="date", how="left", validate="many_to_one")
    x = create_date_features(x).dropna(subset=HISTORY + WEATHER)
    for s in SEASONS:
        x[f"season_{s}"] = x["season"] == s
    x[LEGACY_FEATURES] = x[LEGACY_FEATURES].astype(float)
    return x[["community_area", "date", "crime_count"] + LEGACY_FEATURES].reset_index(drop=True)
