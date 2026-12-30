"""Explanations of the served model on test rows: exact TreeSHAP and permutation importance."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import CFG, FEATURE_GROUPS, FEATURES
from src.models import zoo


def explain(f: zoo.Fitted, calibrate, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns global importance, long-format SHAP sample, and one line per sampled row."""
    rng = np.random.default_rng(CFG["seed"])
    s = test.iloc[np.sort(rng.choice(len(test), min(CFG["export"]["shap_rows"], len(test)), replace=False))].reset_index(drop=True)
    values, base = zoo.contributions(f, s)

    y, score = test["high_crime_day"], average_precision_score(test["high_crime_day"], f.predict(test)["p"])
    drops, shuffled = {}, test.copy()
    for c in FEATURES:
        shuffled[c] = rng.permutation(test[c].to_numpy())
        drops[c] = score - average_precision_score(y, f.predict(shuffled)["p"])
        shuffled[c] = test[c]

    group = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    overall = pd.DataFrame({"feature": FEATURES, "group": [group[c] for c in FEATURES],
                            "mean_abs_shap": np.abs(values).mean(0), "mean_shap": values.mean(0),
                            "permutation_pr_auc_drop": [drops[c] for c in FEATURES]}).sort_values("mean_abs_shap", ascending=False)
    sample = pd.DataFrame({"row": np.repeat(np.arange(len(s)), len(FEATURES)).astype("int32"),
                           "feature": pd.Categorical(np.tile(FEATURES, len(s)), categories=FEATURES),
                           "value": s[FEATURES].to_numpy(float).ravel(), "shap": values.ravel()})
    rows = s[["date", "community_area", "crime_count"]].assign(
        row=np.arange(len(s)), probability=calibrate(f.predict(s)["p"]), actual=s["high_crime_day"].astype(int), base=base)
    return overall, sample, rows
