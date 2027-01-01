"""Results the app shows next to the benchmark: what weather does once the season is taken out,
which days stand out, and four checks on the models (agreement, averaging, ageing, one cutoff per area)."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, Holiday, USFederalHolidayCalendar
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import CFG
from src.evaluation.bootstrap import paired_delta
from src.evaluation.metrics import classification
from src.features.build import panel
from src.features.temporal_features import SEASON_BY_MONTH
from src.features.weather_features import create_weather_features

I, B = CFG["insights"], CFG["evaluation"]["bootstrap"]
MEASURES = ["avg_temp", "temp_range", "PRCP", "SNOW", "AWND"]
# The holiday itself, not the working day on which offices observe it.
SHORT = {"Juneteenth National Independence Day": "Juneteenth", "Birthday of Martin Luther King, Jr.": "Martin Luther King Jr. Day", "Washington's Birthday": "Presidents' Day"}
ACTUAL_HOLIDAYS = [Holiday(SHORT.get(r.name, r.name), month=r.month, day=r.day, offset=r.offset, start_date=r.start_date) for r in USFederalHolidayCalendar.rules]
CONDITIONS = ["is_rain", "is_heavy_rain", "is_snow", "is_heavy_snow", "is_extreme_heat", "is_extreme_cold"]


def _residual(v: np.ndarray, controls: np.ndarray) -> np.ndarray:
    return v - controls @ np.linalg.lstsq(controls, v, rcond=None)[0]


def _controls(days: pd.DatetimeIndex) -> np.ndarray:
    """Year and month, weekday, 1st of the month. What is left compares days within the same month."""
    c = pd.get_dummies(pd.DataFrame({"month": days.strftime("%Y-%m"), "weekday": days.dayofweek.astype(str)}))
    return c.assign(first=days.day == 1).to_numpy(float)


def _slope(x: np.ndarray, y: np.ndarray, days: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slope of every column of y on x, with a confidence interval that resamples whole weeks."""
    block = (days - days[0]).days // B["block_days"]
    xy = pd.DataFrame(y * x[:, None]).groupby(block).sum().to_numpy()
    xx = pd.Series(x * x).groupby(block).sum().to_numpy()
    w = np.random.default_rng(CFG["seed"]).multinomial(len(xx), np.full(len(xx), 1 / len(xx)), B["n_resamples"])
    with np.errstate(invalid="ignore", divide="ignore"):      # a resample can miss a rare condition
        draws = (w @ xy) / (w @ xx)[:, None]
    lo, hi = np.nanquantile(draws, [B["alpha"] / 2, 1 - B["alpha"] / 2], axis=0)
    return xy.sum(0) / xx.sum(), lo, hi


def weather_effects(daily: pd.DataFrame, weather: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """All effects are percent of the average day. `raw` ignores the season, `adjusted` removes it."""
    w = create_weather_features(weather).set_index("date").sort_index()
    city = daily.groupby("date")[["crime_count", "violent_crime_count", "property_crime_count", "drug_crime_count"]].sum().loc[w.index]
    city.columns = ["all", "violent", "property", "drug"]
    city["other"] = city["all"] - city[["violent", "property", "drug"]].sum(axis=1)
    share, controls, ones = 100 * city / city.mean(), _controls(w.index), np.ones((len(w), 1))
    views = {"raw": ones, "adjusted": controls}
    left = {k: _residual(share.to_numpy(float), c) for k, c in views.items()}

    slopes, conditions, correlation = [], [], []
    for view, c in views.items():
        for name, scale in [("avg_temp", I["temp_step_f"]), *((f, 1) for f in CONDITIONS)]:
            if name in CONDITIONS and w[name].sum() < I["min_days"]:
                continue
            effect, lo, hi = _slope(_residual(w[name].to_numpy(float) / scale, c), left[view], w.index)
            rows = [{"view": view, "category": k, "effect_pct": e, "ci_low": a, "ci_high": b}
                    for k, e, a, b in zip(share.columns, effect, lo, hi)]
            if name == "avg_temp":
                slopes += rows
            else:
                conditions.append(rows[0] | {"condition": name, "days": int(w[name].sum())})
        correlation += [{"view": view, "measure": m, "spearman": spearmanr(_residual(w[m].to_numpy(float), c), left[view][:, 0])[0]}
                        for m in MEASURES]

    season = w.index.month.map(SEASON_BY_MONTH)
    by_season = [{"season": s, "category": k, "spearman": spearmanr(w.loc[season == s, "avg_temp"], city.loc[season == s, k])[0]}
                 for s in sorted(set(season)) for k in city]
    low = (w["avg_temp"] // I["temp_step_f"] * I["temp_step_f"]).astype(int)
    curve = share.groupby(low).mean().assign(days=low.value_counts()).query(f"days >= {I['min_days']}").rename_axis("temp_from").reset_index()

    first = pd.Series(w.index.day == 1, w.index)
    holidays = AbstractHolidayCalendar(rules=ACTUAL_HOLIDAYS).holidays(w.index[0], w.index[-1], return_name=True)
    off = pd.Series(left["adjusted"][:, 0], w.index).loc[holidays.index].groupby(holidays).agg(["mean", "min", "max", "size"])
    ranked = city["all"].sort_values()
    quiet, busy = ranked.head(I["extreme_days"]), ranked.tail(I["extreme_days"])[::-1]
    days = [{"kind": kind, "date": d, "crimes": int(n), "first_of_month": bool(first[d]), "holiday": holidays.get(d),
             **{k: float(w.loc[d, k]) for k in ("TMAX", "TMIN", "PRCP", "SNOW", "AWND")}}
            for kind, s in (("quiet", quiet), ("busy", busy)) for d, n in s.items()]

    c = panel(daily).loc[w.index]
    relative = (100 * c / c.mean()).to_numpy(float)
    effect, lo, hi = _slope(_residual(w["avg_temp"].to_numpy() / I["temp_step_f"], controls), _residual(relative, controls), w.index)
    areas = pd.DataFrame({"community_area": c.columns, "effect_pct": effect, "ci_low": lo, "ci_high": hi,
                          "spearman": [spearmanr(w["avg_temp"], c[a])[0] for a in c]})
    noise = _residual(c.to_numpy(float), controls).std(axis=0).mean()
    citywide = next(r["effect_pct"] for r in slopes if r["view"] == "adjusted" and r["category"] == "all")
    return {"temp_step_f": I["temp_step_f"], "area_day": {"mean": c.to_numpy().mean(), "step_effect": c.to_numpy().mean() * citywide / 100, "noise_sd": noise},
            "temperature": slopes, "conditions": conditions, "correlation": correlation,
            "by_season": by_season, "curve": curve.to_dict("records"), "extreme_days": days,
            "holidays": off.rename_axis("holiday").reset_index().to_dict("records")}, areas


def ageing(test: pd.DataFrame) -> pd.DataFrame:
    """Scores per quarter of the test years. The models were never retrained, so this shows how they age."""
    rows = []
    for (m, q), g in test.groupby(["model", test["date"].dt.to_period("Q").astype(str)]):
        y, p = g["high_crime_day"], g["p"]
        both = y.nunique() == 2
        rows.append({"model": m, "quarter": q, "positive_rate": y.mean(), "mean_probability": p.mean(),
                     "roc_auc": roc_auc_score(y, p) if both else np.nan, "pr_auc": average_precision_score(y, p) if both else np.nan})
    return pd.DataFrame(rows)


def _wide(preds: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    p = preds.pivot(index=["date", "community_area"], columns="model", values="p")[models]
    return p, preds.drop_duplicates(["date", "community_area"]).set_index(["date", "community_area"])["high_crime_day"].loc[p.index]


def model_checks(oof: pd.DataFrame, test: pd.DataFrame, choice: dict) -> dict:
    served, trained = choice["served"], [m for m in choice["models"] if m not in ("prevalence", "poisson_window", "legacy_rf")]
    p, y = _wide(test, trained)
    average = p.mean(axis=1)
    cv, cv_y = _wide(oof, trained)
    fold = oof.drop_duplicates(["date", "community_area"]).set_index(["date", "community_area"])["fold"].loc[cv.index]

    def validation(score):
        return float(np.mean([average_precision_score(cv_y[fold == f], score[fold == f]) for f in fold.unique()]))

    # One cutoff per area, set on validation so that every area is flagged as often as the city is today.
    mine, past = test[test["model"] == served], oof[oof["model"] == served]
    one = choice["models"][served]["threshold"]
    flagged = (mine["p"] >= one) if one is not None else mine["p"] >= 0.5
    share = _share_flagged(past, mine, flagged)
    own = mine["p_raw"] >= mine["community_area"].map(past.groupby("community_area")["p"].quantile(1 - share))
    return {"agreement": p.corr("spearman").rename_axis(None).to_dict(),
            "average_of_models": {"models": trained, "validation_pr_auc": validation(cv.mean(axis=1)), "served_validation_pr_auc": validation(cv[served]),
                                  "pr_auc": float(average_precision_score(y, average)), "roc_auc": float(roc_auc_score(y, average)),
                                  "versus_served": paired_delta(y, average, p[served], y.index.get_level_values("date"))},
            "cutoffs": {"one_for_all": _decisions(mine, flagged), "one_per_area": _decisions(mine, own), "share_flagged_in_validation": share}}


def _share_flagged(past: pd.DataFrame, mine: pd.DataFrame, flagged: pd.Series) -> float:
    """Calibration keeps the order, so the lowest flagged raw score is the same cutoff on the validation rows."""
    return float((past["p"] >= mine.loc[flagged, "p_raw"].min()).mean())


def _decisions(d: pd.DataFrame, flag: pd.Series) -> dict:
    m = classification(d["high_crime_day"], flag.astype(float), 0.5)
    y = d["high_crime_day"].astype(bool)
    area = d["community_area"]
    return {k: float(m[k]) for k in ("precision", "recall_pos", "recall_neg", "f1", "mcc")} | {
        "flagged": float(flag.mean()),
        "areas_mostly_false_alarm": int((flag[~y].groupby(area[~y]).mean() > I["extreme_rate"]).sum()),
        "areas_mostly_missed": int(((~flag)[y].groupby(area[y]).mean() > I["extreme_rate"]).sum())}
