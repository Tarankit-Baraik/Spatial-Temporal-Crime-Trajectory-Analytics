"""What each feature group is worth. One model and one set of hyperparameters
throughout, so a change in score comes from the features alone."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import CANDIDATE_GROUPS, FEATURE_GROUPS, FEATURES
from src.evaluation.bootstrap import paired_delta
from src.models import zoo
from src.models.split import folds

MODEL = "lightgbm"


def run_ablation(data, x: pd.DataFrame, horizon: int, params: dict) -> pd.DataFrame:
    """kind = cumulative (delta to the step before), leave_one_out or candidate (delta to all features)."""
    windows = [data.window(x, w)[1:] for w in folds(horizon)]
    base = pd.concat([v[["date", "high_crime_day"]] for _, v in windows])
    y, dates = base["high_crime_day"].to_numpy(), base["date"].to_numpy()

    def oof(features: list[str]) -> list[np.ndarray]:
        return [zoo.fit(MODEL, params, t, horizon, features=features).predict(v)["p"].to_numpy() for t, v in windows]

    def row(kind, step, parts, reference):
        ys = [v["high_crime_day"] for _, v in windows]
        out = {"horizon": horizon, "kind": kind, "step": step,
               "pr_auc": np.mean([average_precision_score(a, b) for a, b in zip(ys, parts)]),
               "roc_auc": np.mean([roc_auc_score(a, b) for a, b in zip(ys, parts)])}
        if reference is None:
            return out | dict.fromkeys(("delta", "ci_low", "ci_high", "delta_roc_auc"), np.nan)
        d = paired_delta(y, np.concatenate(parts), np.concatenate(reference), dates)
        return out | d["pr_auc"] | {"delta_roc_auc": d["roc_auc"]["delta"]}

    rows, used, previous = [], [], None
    for group, cols in FEATURE_GROUPS.items():
        used = used + cols
        parts = oof(used)
        rows.append(row("cumulative", group, parts, previous))
        previous = parts
    full = previous
    for group, cols in FEATURE_GROUPS.items():
        rows.append(row("leave_one_out", group, oof([f for f in FEATURES if f not in cols]), full))
    for group, cols in CANDIDATE_GROUPS.items():
        rows.append(row("candidate", group, oof(FEATURES + cols), full))
    return pd.DataFrame(rows)
