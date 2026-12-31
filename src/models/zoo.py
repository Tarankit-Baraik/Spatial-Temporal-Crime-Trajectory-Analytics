"""Every benchmarked model behind one call: fit(name, ...) -> Fitted.predict(rows).

Count models return an expected count as well; their probability of a high-crime
day is P(count > area threshold) under a negative binomial distribution.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from src.config import CFG, FEATURES, RANDOM_STATE
from src.features.legacy import LEGACY_FEATURES

N_JOBS = CFG["n_jobs"]
MODELS = ["prevalence", "poisson_window", "logistic", "legacy_rf", "lightgbm", "xgboost", "catboost",
          "lightgbm_count", "gru"]
TUNED = ["lightgbm", "xgboost", "catboost", "lightgbm_count"]
COUNT_MODELS = ["poisson_window", "lightgbm_count", "gru"]


@dataclass
class Fitted:
    name: str
    model: object
    features: list[str] = field(default_factory=list)
    alpha: float = 0.0      # negative binomial dispersion: variance = mu + alpha * mu^2

    def matrix(self, x: pd.DataFrame) -> pd.DataFrame:
        return x[self.features].astype("float32")

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        """Columns: p = probability of a high-crime day; mu, alpha = expected count and
        its dispersion (mu is NaN for classifiers)."""
        mu, alpha = np.full(len(x), np.nan), self.alpha
        if self.name == "prevalence":
            p = np.full(len(x), self.model)
        elif self.name == "poisson_window":
            mu, p = x[self.model].to_numpy(float), x["pois_28"].to_numpy(float)
        elif self.name == "gru":
            mu, alpha = self.model.predict(x)
            p = nb_exceeds(mu, alpha, x["threshold"])
        elif self.name == "lightgbm_count":
            mu = self.model.predict(self.matrix(x))
            p = nb_exceeds(mu, alpha, x["threshold"])
        else:
            p = self.model.predict_proba(self.matrix(x))[:, 1]
        return pd.DataFrame({"p": np.asarray(p, float), "mu": mu, "alpha": alpha}, index=x.index)


def nb_exceeds(mu, alpha, threshold) -> np.ndarray:
    r = 1 / np.maximum(alpha, 1e-6)
    return nbinom.sf(np.asarray(threshold, float), r, r / (r + np.asarray(mu, float)))


def dispersion(y, mu) -> float:
    """Method-of-moments estimate of alpha in variance = mu + alpha * mu^2."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return max(float((((y - mu) ** 2 - mu)).sum() / (mu ** 2).sum()), 1e-6)


def fit(name: str, params: dict, train: pd.DataFrame, horizon: int, counts: pd.DataFrame | None = None,
        threshold: pd.Series | None = None, features: list[str] | None = None) -> Fitted:
    """`train` is a FoldState-applied feature table that also carries the legacy columns
    for legacy_rf. `counts` and `threshold` are needed by the GRU only."""
    feats = features or (LEGACY_FEATURES if name == "legacy_rf" else FEATURES)
    y, n = train["high_crime_day"].astype(int), train["crime_count"]
    if name == "prevalence":
        return Fitted(name, float(y.mean()))
    if name == "poisson_window":
        return Fitted(name, CFG["models"]["poisson_window"])
    if name == "gru":
        from src.models.gru import GRUModel     # torch is a training-only dependency
        return Fitted(name, GRUModel(horizon).fit(train, counts, threshold))

    f = Fitted(name, None, feats)
    x = f.matrix(train)
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        f.model = make_pipeline(StandardScaler(), LogisticRegression(**CFG["models"]["logistic"])).fit(x, y)
    elif name == "legacy_rf":
        from sklearn.ensemble import RandomForestClassifier
        f.model = RandomForestClassifier(**CFG["models"]["legacy_rf"], random_state=RANDOM_STATE, n_jobs=N_JOBS).fit(x, y)
    elif name in ("lightgbm", "lightgbm_count"):
        import lightgbm as lgb
        common = dict(subsample_freq=1, random_state=RANDOM_STATE, n_jobs=N_JOBS, verbose=-1, deterministic=True,
                      force_row_wise=True, **params)
        if name == "lightgbm":
            f.model = lgb.LGBMClassifier(**common).fit(x, y)
        else:
            f.model = lgb.LGBMRegressor(objective="poisson", **common).fit(x, n)
            f.alpha = dispersion(n, f.model.predict(x))
    elif name == "xgboost":
        import xgboost as xgb
        f.model = xgb.XGBClassifier(tree_method="hist", random_state=RANDOM_STATE, n_jobs=N_JOBS, **params).fit(x, y)
    elif name == "catboost":
        import catboost as cb
        f.model = cb.CatBoostClassifier(random_seed=RANDOM_STATE, thread_count=N_JOBS, verbose=0,
                                        allow_writing_files=False, **params).fit(x, y)
    else:
        raise ValueError(f"Unknown model '{name}'. Known: {MODELS}")
    return f


def contributions(f: Fitted, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Exact TreeSHAP values and base values from the libraries themselves.
    Units: log-odds for classifiers, log expected count for lightgbm_count."""
    m = f.matrix(x)
    if f.name in ("lightgbm", "lightgbm_count"):
        s = np.asarray(f.model.predict(m, pred_contrib=True))
    elif f.name == "xgboost":
        import xgboost as xgb
        s = f.model.get_booster().predict(xgb.DMatrix(m), pred_contribs=True)
    elif f.name == "catboost":
        import catboost as cb
        s = f.model.get_feature_importance(cb.Pool(m), type="ShapValues")
    else:
        raise ValueError(f"No exact SHAP values for '{f.name}'.")
    return s[:, :-1], s[:, -1]
