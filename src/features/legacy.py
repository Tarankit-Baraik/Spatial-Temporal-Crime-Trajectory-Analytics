"""The original project's 30 model inputs, kept so its Random Forest stays a fair
reference point. Horizon 1 reproduces notebook 07 exactly. Larger horizons shift
the crime history by the same extra days every other model has to accept."""
import pandas as pd

from src.config import CFG
from src.features.crime_lags import create_crime_lag_features
from src.features.temporal_features import create_date_features
from src.features.weather_features import create_weather_features

CALENDAR, WEATHER, HISTORY, SEASONS = (CFG["features"]["legacy"][k] for k in ("calendar", "weather", "history", "seasons"))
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
