"""The numbers on the weather and ageing pages, checked on data where the truth is known."""
import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.evaluation.insights import ageing, model_checks, weather_effects

STEP = CFG["insights"]["temp_step_f"]


def _weather_and_crime(per_step: float, season_only: bool) -> dict:
    """Three years and four areas. Crime rises by `per_step` percent per temperature step, or only with the season."""
    rng, days = np.random.default_rng(3), pd.date_range("2021-01-01", "2023-12-31")
    season = 50 - 25 * np.cos(2 * np.pi * (days.dayofyear - 15) / 365)
    temp = season + rng.normal(0, 8, len(days))
    weather = pd.DataFrame({"date": days, "TMAX": temp + 8, "TMIN": temp - 8, "PRCP": 0.0, "SNOW": 0.0, "AWND": 9.0})
    driver = pd.Series(season).groupby(days.strftime("%Y-%m")).transform("mean").to_numpy() if season_only else temp
    level = 500 * (1 + per_step / 100 * (driver - 50) / STEP) + 300 * (days.day == 1)
    daily = pd.concat([pd.DataFrame({"date": days, "community_area": a, "crime_count": rng.poisson(level)}) for a in (1, 2, 3, 4)])
    for c in ("violent", "property", "drug"):
        daily[f"{c}_crime_count"] = daily["crime_count"] // 4
    effects, areas = weather_effects(daily, weather)
    slope = {r["view"]: r for r in effects["temperature"] if r["category"] == "all"}
    return {"slope": slope, "effects": effects, "areas": areas}


def test_planted_temperature_effect_is_recovered():
    found = _weather_and_crime(4.0, season_only=False)
    adjusted = found["slope"]["adjusted"]
    assert adjusted["ci_low"] < 4.0 < adjusted["ci_high"] and adjusted["effect_pct"] == pytest.approx(4.0, abs=0.4)
    assert (found["areas"]["ci_low"] > 0).all()
    busy = [d for d in found["effects"]["extreme_days"] if d["kind"] == "busy"]
    assert all(d["first_of_month"] for d in busy)


def test_effect_of_the_season_alone_disappears_within_a_month():
    slope = _weather_and_crime(4.0, season_only=True)["slope"]
    assert slope["raw"]["effect_pct"] > 2
    assert slope["adjusted"]["ci_low"] < 0 < slope["adjusted"]["ci_high"]


def test_ageing_scores_each_quarter_alone():
    days = pd.to_datetime(["2024-01-05", "2024-02-05", "2024-04-05", "2024-05-05"])
    out = ageing(pd.DataFrame({"model": "m", "date": days, "high_crime_day": [0, 1, 1, 1], "p": [0.2, 0.6, 0.5, 0.7]})).set_index("quarter")
    assert out.loc["2024Q1", "roc_auc"] == 1 and out.loc["2024Q1", "mean_probability"] == pytest.approx(0.4)
    assert np.isnan(out.loc["2024Q2", "roc_auc"])      # only one class, so there is nothing to rank


def test_own_cutoffs_flag_an_area_that_one_cutoff_ignores():
    """Area 2 has lower scores throughout. One cutoff never flags it, its own cutoff does."""
    rng = np.random.default_rng(5)

    def predictions(start: str) -> pd.DataFrame:
        rows = []
        for area, shift in ((1, 0.3), (2, 0.0)):
            days = pd.date_range(start, periods=400)
            y = rng.random(400) < 0.3
            p = shift + 0.1 + 0.25 * y + rng.uniform(0, 0.1, 400)
            rows += [pd.DataFrame({"model": m, "date": days, "community_area": area, "high_crime_day": y.astype(int), "p": p + k, "p_raw": p + k, "fold": "a"})
                     for m, k in (("good", 0.0), ("other", 0.001))]
        return pd.concat(rows, ignore_index=True)
    choice = {"served": "good", "models": {"good": {"threshold": 0.5}, "other": {"threshold": 0.5}, "prevalence": {"threshold": None}}}
    out = model_checks(predictions("2022-01-01"), predictions("2024-01-01"), choice)
    assert out["cutoffs"]["one_for_all"]["areas_mostly_missed"] == 1
    assert out["cutoffs"]["one_per_area"]["areas_mostly_missed"] == 0
    assert out["cutoffs"]["one_per_area"]["flagged"] == pytest.approx(out["cutoffs"]["one_for_all"]["flagged"], abs=0.05)
    assert out["agreement"]["good"]["other"] > 0.99 and out["average_of_models"]["models"] == ["good", "other"]
