"""Inference with the served model. Builds the feature row with the same code as
training (src.features.build), so there is no second implementation to drift."""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CFG, FEATURE_GROUPS, MODELS_DIR
from src.evaluation.calibration import Platt
from src.features.build import FoldState, build_features
from src.models import zoo

BUNDLE = MODELS_DIR / "served_model.joblib"
COUNT_COLS = ["crime_count", "violent_crime_count", "property_crime_count", "drug_crime_count"]
WEATHER_INPUTS = ["TMAX", "TMIN", "PRCP", "SNOW", "AWND"]
WEATHER_RANGE = {"TMAX": (-30, 115), "TMIN": (-40, 95), "PRCP": (0, 12), "SNOW": (0, 30), "AWND": (0, 60)}
RECENT_DAYS = 28


@dataclass(frozen=True)
class Bundle:
    classifier: zoo.Fitted
    count_model: zoo.Fitted
    calibrator: Platt
    threshold: float            # operating point on calibrated probabilities
    interval_quantile: float    # conformal, from out-of-fold errors
    state: FoldState
    horizon: int
    version: str

    def save(self, path: Path = BUNDLE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)


def load_bundle(path: Path = BUNDLE) -> Bundle:
    """Only load files this repository's pipeline wrote: joblib can execute code on load."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.cli run` first.")
    return joblib.load(path)


def usual_weather(weather: pd.DataFrame, date: pd.Timestamp) -> dict[str, float]:
    """Observed values when the day is on record, else the average of the same time of year."""
    seen = weather[weather["date"] == date]
    if seen.empty:
        gap = (weather["date"].dt.dayofyear - date.dayofyear).abs()
        seen = weather[np.minimum(gap, 365 - gap) <= 7]
    return {c: float(seen[c].mean()) for c in WEATHER_INPUTS}


def _check_weather(w: dict[str, float]) -> None:
    bad = {k: w[k] for k, (lo, hi) in WEATHER_RANGE.items() if not lo <= w[k] <= hi}
    if bad:
        raise ValueError(f"Weather outside the plausible range: {bad}")
    if w["TMAX"] < w["TMIN"]:
        raise ValueError("The daily high must not be below the daily low.")


def feature_row(b: Bundle, history: pd.DataFrame, weather: pd.DataFrame, adjacency: pd.DataFrame, area: int, date,
                recent_change: float = 0.0, day_weather: dict[str, float] | None = None) -> pd.DataFrame:
    """One row for (area, date). `recent_change` = 0.2 means 20% more crime in that area
    during the last 28 published days than was recorded."""
    date = pd.Timestamp(date)
    if recent_change < -1:
        raise ValueError("recent_change cannot be below -100%.")
    known = history[history["date"] <= date - pd.Timedelta(days=b.horizon)].copy()
    if area not in b.state.threshold.index:
        raise ValueError(f"Unknown community area: {area}")
    if known.empty or known["date"].max() < date - pd.Timedelta(days=b.horizon):
        raise ValueError(f"{date.date()} is too far from the recorded data (ends {history['date'].max().date()}).")
    if recent_change:
        recent = (known["community_area"] == area) & (known["date"] > known["date"].max() - pd.Timedelta(days=RECENT_DAYS))
        known[COUNT_COLS] = known[COUNT_COLS].astype(float)
        known.loc[recent, COUNT_COLS] *= 1 + recent_change
    day_weather = day_weather or usual_weather(weather, date)
    _check_weather(day_weather)
    day = pd.DataFrame([{"date": date, **{c: float(day_weather[c]) for c in WEATHER_INPUTS}}])
    x = b.state.apply(build_features(known, day, adjacency, b.horizon, dates=[date]))
    if x.empty:
        raise ValueError(f"Not enough history before {date.date()} to build the features.")
    return x[x["community_area"] == area].reset_index(drop=True)


def predict_row(b: Bundle, row: pd.DataFrame) -> dict:
    p = float(b.calibrator(b.classifier.predict(row)["p"])[0])
    c = b.count_model.predict(row).iloc[0]
    half = b.interval_quantile * np.sqrt(c["mu"] + c["alpha"] * c["mu"] ** 2)
    values, base = zoo.contributions(b.classifier, row)
    group = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    parts = pd.DataFrame({"feature": b.classifier.features, "value": row[b.classifier.features].iloc[0].to_numpy(float),
                          "shap": values[0]})
    parts["group"] = parts["feature"].map(group)
    return {"probability": p, "high_crime": p >= b.threshold, "operating_threshold": b.threshold,
            "area_threshold": float(row["threshold"].iloc[0]), "expected_count": float(c["mu"]),
            "interval": (max(0.0, float(c["mu"] - half)), float(c["mu"] + half)), "coverage": CFG["evaluation"]["interval_coverage"],
            "base": float(base[0]), "contributions": parts.sort_values("shap", key=np.abs, ascending=False).reset_index(drop=True)}
