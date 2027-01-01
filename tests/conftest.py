"""Tests run on synthetic data under build/, never on the real files."""
import os

os.environ["CRIME_CONFIG_OVERLAY"] = "config.fast.yaml"     # before anything imports src.config
os.environ["CASE_VERSION"] = "fixed"     # Home.py must not drop the modules that tests patch

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def data():
    """Four areas, three years of daily counts, with matching weather and neighbors."""
    from src.models.train import Data
    rng = np.random.default_rng(0)
    days, areas = pd.date_range("2021-01-01", "2023-12-31"), [1, 2, 3, 4]
    daily = pd.MultiIndex.from_product([areas, days], names=["community_area", "date"]).to_frame(index=False)
    n = rng.poisson(np.repeat([2, 4, 6, 9], len(days)))
    daily["crime_count"], daily["violent_crime_count"] = n, rng.binomial(n, 0.3)
    daily["property_crime_count"], daily["drug_crime_count"] = rng.binomial(n - daily["violent_crime_count"], 0.6), 0
    high = 55 + 28 * np.sin(2 * np.pi * (days.dayofyear - 100) / 365) + rng.normal(0, 5, len(days))
    weather = pd.DataFrame({"date": days, "TMAX": high, "TMIN": high - 15, "PRCP": rng.exponential(0.1, len(days)),
                            "SNOW": 0.0, "AWND": 9.0})
    adjacency = pd.DataFrame([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], index=areas, columns=areas)
    return Data(daily, weather, adjacency)
