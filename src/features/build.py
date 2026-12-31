"""Horizon-aware feature table for community_area x date.

One function serves training and inference, so the two cannot diverge. Work is
done on date x area matrices. Every crime-derived feature starts from `s`, the
count matrix shifted by `horizon` days, so a row for day t only sees counts up
to day t - horizon.

Two steps:
  build_features()  needs no training data (lags, calendar, weather, neighbors)
  FoldState         everything learned from a training window (threshold,
                    climatology, area encodings), fitted per fold

Arrest-based features are deliberately absent: an arrest is recorded after the
incident, so its historical value is not what was known on the prediction day.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.stats import poisson

from src.config import CFG
from src.features.weather_features import create_weather_features

F = CFG["features"]
WEATHER_COLS = ["avg_temp", "temp_range", "PRCP", "SNOW", "AWND",
                "is_heavy_rain", "is_heavy_snow", "is_extreme_heat", "is_extreme_cold"]


def panel(daily: pd.DataFrame, col: str = "crime_count") -> pd.DataFrame:
    """Long daily frame -> date x area matrix. Fails on gaps instead of imputing them."""
    p = daily.pivot(index="date", columns="community_area", values=col).sort_index().astype(float)
    full = pd.date_range(p.index.min(), p.index.max(), freq="D")
    if len(full) != len(p) or p.isna().to_numpy().any():
        raise ValueError(f"'{col}' grid is incomplete: {len(p)} of {len(full)} dates, "
                         f"{int(p.isna().to_numpy().sum())} missing cells.")
    return p


def _calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    day = pd.Timedelta(days=1)
    hol = USFederalHolidayCalendar().holidays(dates.min() - 2 * day, dates.max() + 2 * day)
    near = hol.union(hol - day).union(hol + day)
    dow, doy = dates.dayofweek, dates.dayofyear
    return pd.DataFrame({
        "dow": dow, "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "is_weekend": dow >= 5, "day_of_month": dates.day,
        "is_month_start": dates.is_month_start, "is_month_end": dates.is_month_end,
        "is_holiday": dates.isin(hol), "near_holiday": dates.isin(near),
    }, index=dates).astype(float)


def _trailing_anomaly(s: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Trailing median/MAD rule on already-shifted counts. Flags, never removes."""
    a = F["anomaly"]
    prior = s.shift(1)
    med = prior.rolling(a["window"], min_periods=a["count_window"]).median()
    mad = (prior - med).abs().rolling(a["window"], min_periods=a["count_window"]).median() * 1.4826
    z = ((s - med).abs() / mad.clip(lower=1.0)).fillna(0.0)
    return {"anomaly_days": (z > a["z"]).astype(float).rolling(a["count_window"]).sum(),
            "anomaly_peak": z.rolling(a["count_window"]).max()}


def build_features(daily: pd.DataFrame, weather: pd.DataFrame, adjacency: pd.DataFrame, horizon: int,
                   dates: pd.DatetimeIndex | None = None, with_candidates: bool = False) -> pd.DataFrame:
    """Rows = dates x areas. `dates` defaults to every day in `daily`; it may reach
    up to `horizon` days past the last observed day (a true forecast)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1; 0 would use the day being predicted.")
    c = panel(daily)
    observed = c.index
    dates = observed if dates is None else pd.DatetimeIndex(dates)
    if dates.max() > observed.max() + pd.Timedelta(days=horizon):
        raise ValueError(f"Cannot predict {dates.max().date()}: data ends {observed.max().date()}, horizon {horizon}.")
    idx = pd.date_range(observed.min(), max(observed.max(), dates.max()), freq="D")
    c = c.reindex(idx)
    s = c.shift(horizon)
    roll = {w: s.rolling(w).mean() for w in F["rolling_windows"]}

    # Most recent same-weekday lags that are already published at this horizon.
    first_week = -(-horizon // 7)
    weekly = [c.shift(7 * k) for k in range(first_week, first_week + F["same_weekday_weeks"])]

    w = adjacency.loc[c.columns, c.columns].to_numpy(float)
    w = w / np.maximum(w.sum(1, keepdims=True), 1)
    neighbor = {k: pd.DataFrame(roll[k].to_numpy() @ w.T, index=idx, columns=c.columns) for k in (7, 28)}
    city = {k: roll[k].sum(axis=1, min_count=1) for k in (7, 28, 90)}

    m = {
        "lag_first": s, "lag_weekday": weekly[0],
        **{f"roll_{k}": v for k, v in roll.items()},
        "std_28": s.rolling(F["std_window"]).std(),
        "ewm": s.ewm(halflife=F["ewm_halflife"]).mean(),
        "weekday_mean": sum(weekly) / len(weekly),
        "trend_7_28": (roll[7] + 1) / (roll[28] + 1), "trend_28_90": (roll[28] + 1) / (roll[90] + 1),
        "neighbor_roll_7": neighbor[7], "neighbor_roll_28": neighbor[28],
        "neighbor_trend": (neighbor[7] + 1) / (neighbor[28] + 1),
    }
    total = s.rolling(F["mix_window"]).sum()
    for k in ("violent", "property", "drug"):
        part = panel(daily, f"{k}_crime_count").reindex(idx).shift(horizon)
        m[f"{k}_share"] = part.rolling(F["mix_window"]).sum() / (total + 1)
    if with_candidates:
        m |= _trailing_anomaly(s)

    by_day = _calendar(idx)
    by_day["city_trend_7_90"] = city[7] / city[90]
    by_day["city_trend_28_90"] = city[28] / city[90]
    wx = create_weather_features(weather.set_index("date").sort_index())[WEATHER_COLS].astype(float)
    if not dates.isin(wx.index).all():
        raise ValueError(f"No weather for {dates[~dates.isin(wx.index)][:3].tolist()}")
    by_day = by_day.join(wx)

    areas = c.columns.to_numpy()
    pos = idx.get_indexer(dates)
    out = pd.DataFrame({"date": np.repeat(dates.to_numpy(), len(areas)), "community_area": np.tile(areas, len(dates)),
                        "crime_count": c.to_numpy()[pos].ravel(),
                        **{k: v.to_numpy()[pos].ravel() for k, v in m.items()},
                        **{k: np.repeat(by_day[k].to_numpy()[pos], len(areas)) for k in by_day}})
    # Warm-up rows have no 90-day history. Only the first months of the first year are affected.
    return out.dropna(subset=list(m)).reset_index(drop=True)


def _harmonics(dates: pd.Series) -> np.ndarray:
    t = 2 * np.pi * dates.dt.dayofyear.to_numpy() / 365.25
    return np.column_stack([np.ones_like(t), np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t)])


@dataclass(frozen=True)
class FoldState:
    """Everything learned from a training window. Apply it unchanged to later data."""
    threshold: pd.Series        # per area: 75th percentile of daily counts
    area_rate: pd.Series        # per area: smoothed share of high-crime days
    area_mean: pd.Series
    area_dispersion: pd.Series  # variance / mean
    climatology: np.ndarray     # yearly temperature cycle coefficients
    train_end: pd.Timestamp
    threshold_end: pd.Timestamp

    @classmethod
    def fit(cls, daily: pd.DataFrame, weather: pd.DataFrame, train_end) -> "FoldState":
        """Uses rows with date <= train_end; thresholds also stop at target.threshold_end."""
        train_end = pd.Timestamp(train_end)
        threshold_end = min(train_end, pd.Timestamp(CFG["target"]["threshold_end"]))
        c = panel(daily).loc[:train_end]
        threshold = c.loc[:threshold_end].quantile(CFG["target"]["percentile"])
        hits, n, prior, k = (c > threshold).sum(), len(c), float((c > threshold).to_numpy().mean()), F["encoding_prior_days"]
        wx = weather[weather["date"] <= train_end]
        temp = (wx["TMAX"] + wx["TMIN"]).to_numpy(float) / 2
        return cls(threshold=threshold, area_rate=(hits + k * prior) / (n + k), area_mean=c.mean(),
                   area_dispersion=c.var() / c.mean(), train_end=train_end, threshold_end=threshold_end,
                   climatology=np.linalg.lstsq(_harmonics(wx["date"]), temp, rcond=None)[0])

    def apply(self, x: pd.DataFrame) -> pd.DataFrame:
        area = x["community_area"]
        thr = area.map(self.threshold).astype(float)
        if thr.isna().any():
            raise ValueError(f"Unknown community areas: {sorted(area[thr.isna()].unique())}")
        scale = np.sqrt(thr + 1)
        new = {"threshold": thr, "temp_anomaly": x["avg_temp"] - _harmonics(x["date"]) @ self.climatology,
               "pois_28": poisson.sf(thr, x["roll_28"]), "pois_90": poisson.sf(thr, x["roll_90"]),
               "area_rate": area.map(self.area_rate), "area_mean": area.map(self.area_mean),
               "area_dispersion": area.map(self.area_dispersion)}
        for col in ("roll_7", "roll_28", "roll_90", "ewm", "weekday_mean"):
            new[f"rel_{col}"] = (x[col] - thr) / scale
        out = x.assign(**new)
        out["high_crime_day"] = (out["crime_count"] > thr).astype(float).where(out["crime_count"].notna())
        return out
