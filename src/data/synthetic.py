"""Synthetic raw files with the real schema: nine square areas, five years.

SYNTHETIC DATA. It exists so tests and `--fast` runs need no download. Numbers
produced from it say nothing about Chicago.
"""
import json

import numpy as np
import pandas as pd

from src.config import CFG, END_DATE, START_DATE
from src.data.snapshot import RAW_FILES

TYPES = np.array(["THEFT", "BATTERY", "CRIMINAL DAMAGE", "ASSAULT", "NARCOTICS", "DECEPTIVE PRACTICE", "OTHER OFFENSE"])
SHARES = np.array([0.28, 0.20, 0.15, 0.12, 0.05, 0.10, 0.10])


def write_synthetic_raw() -> None:
    rng = np.random.default_rng(CFG["seed"])
    days = pd.date_range(START_DATE, END_DATE, freq="D")
    season = np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 100) / 365.25)
    temp = 52 + 25 * season + rng.normal(0, 7, len(days))

    level = np.linspace(2, 8, 9)
    drift = np.cumsum(rng.normal(0, 0.012, (len(days), 9)), axis=0)
    mu = level * np.exp(0.12 * season[:, None] + 0.004 * (temp - 52)[:, None] + 0.25 * (days.day == 1)[:, None]
                        + 0.08 * (days.dayofweek == 4)[:, None] + np.clip(drift, -0.5, 0.5))
    n = rng.poisson(rng.gamma(20, mu / 20))
    day, area = (np.repeat(v.ravel(), n.ravel()) for v in np.indices(n.shape))
    when = days.to_numpy()[day] + rng.integers(0, 86400, len(day)).astype("timedelta64[s]")
    order = np.argsort(when)
    day, area, when = day[order], area[order], when[order]
    lon, lat = -87.7 + 0.02 * (area % 3) + 0.01, 41.8 + 0.02 * (area // 3) + 0.01
    crime = pd.DataFrame({
        "id": np.arange(len(day)).astype(str), "case_number": [f"SYN{i}" for i in range(len(day))],
        "date": pd.Series(when).dt.strftime("%Y-%m-%dT%H:%M:%S.000"), "block": "000XX W SYNTHETIC ST", "iucr": "0000",
        "primary_type": rng.choice(TYPES, len(day), p=SHARES), "description": "SYNTHETIC", "location_description": "STREET",
        "arrest": rng.random(len(day)) < 0.13, "domestic": rng.random(len(day)) < 0.18, "beat": "0111", "district": "001",
        "ward": "1", "community_area": (area + 1).astype(str), "fbi_code": "00", "x_coordinate": "0", "y_coordinate": "0",
        "latitude": lat.astype(str), "longitude": lon.astype(str)})
    crime.loc[crime.index[:5], "community_area"] = None     # exercises the documented drop

    weather = pd.DataFrame({
        "DATE": days.strftime("%Y-%m-%d"), "AWND": rng.gamma(9, 1.1, len(days)).round(1).astype(str), "STATION": "SYNTHETIC",
        "SNOW": np.where((temp < 32) & (rng.random(len(days)) < 0.2), 2.0, 0.0).astype(str),
        "TMAX": (temp + 9).round().astype(int).astype(str), "TMIN": (temp - 9).round().astype(int).astype(str),
        "PRCP": np.where(rng.random(len(days)) < 0.3, rng.exponential(0.3, len(days)), 0).round(2).astype(str)})

    def square(k):
        x, y = -87.7 + 0.02 * (k % 3), 41.8 + 0.02 * (k // 3)
        return [[[x, y], [x + 0.02, y], [x + 0.02, y + 0.02], [x, y + 0.02], [x, y]]]
    geo = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"community": f"SYNTHETIC {k + 1}", "area_num_1": str(k + 1)},
         "geometry": {"type": "Polygon", "coordinates": square(k)}} for k in range(9)]}

    for p in RAW_FILES.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    crime.to_parquet(RAW_FILES["crime"], index=False)
    weather.to_parquet(RAW_FILES["weather"], index=False)
    RAW_FILES["boundaries"].write_text(json.dumps(geo), encoding="utf8")
