"""Data diagnostics: column profiles, outlier limits, split summaries and drift."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import CFG, FEATURE_GROUPS, FEATURES
from src.preprocessing.missing_values import missing_value_report

E = CFG["evaluation"]


def profile(df: pd.DataFrame) -> list[dict]:
    report = missing_value_report(df)
    report["unique"] = df.nunique()
    return report.reset_index(names="column").to_dict("records")


def outlier_limits(daily: pd.DataFrame) -> list[dict]:
    """Upper IQR fence of daily counts per area. Reported only; no row is removed."""
    q = daily.groupby("community_area")["crime_count"].quantile([0.25, 0.75]).unstack()
    fence = q[0.75] + E["outlier_iqr"] * (q[0.75] - q[0.25])
    above = daily["crime_count"] > daily["community_area"].map(fence)
    on_first = daily["date"].dt.day == 1
    return [{"community_area": int(a), "upper_fence": float(f), "days_above": int(above[daily["community_area"] == a].sum()),
             "days_above_on_month_start": int((above & on_first)[daily["community_area"] == a].sum())}
            for a, f in fence.items()]


def psi(reference: pd.Series, current: pd.Series, bins: int = E["psi_bins"]) -> float:
    """Population stability index over reference quantile bins. Above 0.25 is usually called a large shift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 3:     # flags and near-constant columns: compare values directly
        values = np.union1d(reference.unique(), current.unique())
        r, c = (s.value_counts().reindex(values, fill_value=0).to_numpy(float) for s in (reference, current))
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r, c = (np.histogram(s, edges)[0].astype(float) for s in (reference, current))
    r, c = np.clip(r / r.sum(), 1e-4, None), np.clip(c / c.sum(), 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


def drift_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    group = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    return pd.DataFrame([{"feature": f, "group": group[f], "psi": psi(train[f], test[f]),
                          "ks": ks_2samp(train[f], test[f]).statistic,
                          "train_mean": train[f].mean(), "test_mean": test[f].mean()} for f in FEATURES]
                        ).sort_values("psi", ascending=False)


def split_summary(x: pd.DataFrame) -> pd.DataFrame:
    """`x` carries a `split` column. One row per feature and split."""
    cols = ["crime_count", "high_crime_day"] + FEATURES
    parts = []
    for name, g in x.groupby("split"):
        q = g[cols].quantile([0.05, 0.5, 0.95])
        parts.append(pd.DataFrame({"feature": cols, "split": name, "mean": g[cols].mean().to_numpy(),
                                   "std": g[cols].std().to_numpy(), "p05": q.loc[0.05].to_numpy(),
                                   "p50": q.loc[0.5].to_numpy(), "p95": q.loc[0.95].to_numpy()}))
    return pd.concat(parts, ignore_index=True)
