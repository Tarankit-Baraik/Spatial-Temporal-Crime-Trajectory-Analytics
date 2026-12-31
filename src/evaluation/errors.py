"""Where and how the models fail on the test years. Input: predictions of one horizon
with columns model, date, community_area, crime_count, high_crime_day, threshold, p, mu, alpha."""
import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm
from sklearn.metrics import roc_auc_score

from src.config import CFG
from src.features.temporal_features import SEASON_BY_MONTH

RNG = CFG["seed"]


def _confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"tn": int((~y & ~pred).sum()), "fp": int((~y & pred).sum()), "fn": int((y & ~pred).sum()), "tp": int((y & pred).sum())}


def threshold_counts(preds: pd.DataFrame) -> pd.DataFrame:
    """Confusion counts on a grid, so the app's threshold slider needs no computation."""
    rows, step = [], CFG["evaluation"]["threshold_step"]
    for name, m in preds.groupby("model"):
        for year, g in [("all", m), *((str(k), v) for k, v in m.groupby(m["date"].dt.year))]:
            y, p = g["high_crime_day"].to_numpy(bool), g["p"].to_numpy()
            rows += [{"model": name, "year": year, "threshold": round(t, 2), **_confusion(y, p >= t)}
                     for t in np.arange(step, 1 - step / 2, step)]
    return pd.DataFrame(rows)


def volume_tier(preds: pd.DataFrame) -> pd.Series:
    """Terciles of the area threshold: quiet, medium and busy areas."""
    area = preds.groupby("community_area")["threshold"].first().rank(method="first")
    return preds["community_area"].map(pd.qcut(area, 3, labels=["low", "medium", "high"]).astype(str))


def segments(preds: pd.DataFrame, thresholds: dict[str, float | None]) -> pd.DataFrame:
    d = preds["date"].dt
    cuts = {"community_area": preds["community_area"], "month": d.month, "weekday": d.dayofweek, "year": d.year,
            "season": d.month.map(SEASON_BY_MONTH), "volume": volume_tier(preds),
            "month_start": np.where(d.day == 1, "1st", "other")}
    rows = []
    for segment, key in cuts.items():
        for (name, value), g in preds.groupby(["model", pd.Series(key, index=preds.index, name="value")]):
            y, p, t = g["high_crime_day"].to_numpy(bool), g["p"].to_numpy(), thresholds[name]
            c = _confusion(y, p >= (t if t is not None else 2))
            rows.append({"model": name, "segment": segment, "value": str(value), "n": len(g), "positive_rate": y.mean(),
                         "mean_probability": p.mean(), "brier": ((p - y) ** 2).mean(),
                         "roc_auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                         "fp_rate": c["fp"] / max((~y).sum(), 1), "fn_rate": c["fn"] / max(y.sum(), 1),
                         "error_rate": (c["fp"] + c["fn"]) / len(g)})
    return pd.DataFrame(rows)


def month_weekday(preds: pd.DataFrame, thresholds: dict[str, float | None]) -> pd.DataFrame:
    t = preds["model"].map(lambda m: thresholds[m] if thresholds[m] is not None else 2.0)
    wrong = (preds["p"] >= t) != preds["high_crime_day"].astype(bool)
    return (wrong.groupby([preds["model"], preds["date"].dt.month.rename("month"), preds["date"].dt.dayofweek.rename("weekday")])
            .mean().rename("error_rate").reset_index())


def daily_forecast(preds: pd.DataFrame) -> pd.DataFrame:
    g = preds.dropna(subset=["mu"]).groupby(["model", "date"])
    return g.agg(actual=("crime_count", "sum"), predicted=("mu", "sum")).reset_index()


def residuals(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Histogram, Q-Q points and a scatter sample for every model that predicts counts.

    The Q-Q plot uses randomized quantile residuals: raw residuals of count data are
    never normal, but these are standard normal when the predicted distribution is right."""
    hist, qq, sample = [], [], []
    for name, g in preds.dropna(subset=["mu"]).groupby("model"):
        rng = np.random.default_rng(RNG)
        n, mu, r = g["crime_count"].to_numpy(), g["mu"].to_numpy(), 1 / np.maximum(g["alpha"].to_numpy(), 1e-6)
        res = n - mu
        c, e = np.histogram(res, np.linspace(*np.quantile(res, [0.001, 0.999]), 41))
        hist.append(pd.DataFrame({"model": name, "left": e[:-1], "right": e[1:], "count": c}))
        prob = r / (r + mu)
        lo, hi = nbinom.cdf(n - 1, r, prob), nbinom.cdf(n, r, prob)
        z = np.sort(norm.ppf(np.clip(rng.uniform(lo, hi), 1e-6, 1 - 1e-6)))
        q = np.linspace(0.001, 0.999, 200)
        qq.append(pd.DataFrame({"model": name, "theoretical": norm.ppf(q), "observed": np.quantile(z, q)}))
        i = rng.choice(len(g), min(CFG["export"]["scatter_rows"], len(g)), replace=False)
        sample.append(pd.DataFrame({"model": name, "predicted": mu[i], "residual": res[i], "actual": n[i],
                                    "volume": volume_tier(g).to_numpy()[i]}))
    return tuple(pd.concat(v, ignore_index=True) for v in (hist, qq, sample))


def _spread(g: pd.DataFrame) -> np.ndarray:
    return np.sqrt(g["mu"] + g["alpha"] * g["mu"] ** 2).to_numpy()


def conformal(oof: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Split-conformal count interval: mu +/- quantile * predicted spread. The quantile comes
    from out-of-fold errors, and coverage is then checked on the untouched test years."""
    target = CFG["evaluation"]["interval_coverage"]
    score = np.abs(oof["crime_count"] - oof["mu"]).to_numpy() / _spread(oof)
    q = float(np.quantile(score, min(np.ceil((len(score) + 1) * target) / len(score), 1.0)))
    inside = np.abs(test["crime_count"] - test["mu"]).to_numpy() <= q * _spread(test)
    by = {"all": inside.mean()} | {str(y): inside[(test["date"].dt.year == y).to_numpy()].mean() for y in test["date"].dt.year.unique()}
    tier = volume_tier(test).to_numpy()
    return {"target": target, "quantile": q, "coverage": by | {f"volume_{t}": inside[tier == t].mean() for t in ("low", "medium", "high")},
            "mean_width": float((2 * q * _spread(test)).mean())}
