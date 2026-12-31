"""Benchmark in three separate steps, so the test years cannot influence a choice:
  1. cross_validate()  out-of-fold predictions, 2021-2023 only
  2. select()          calibration, thresholds, champion; written to disk
  3. score_test()      refit on 2021-2023, score 2024-2025 with those choices
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import CFG
from src.evaluation import metrics
from src.evaluation.bootstrap import paired_delta
from src.evaluation.calibration import Platt, pick_threshold
from src.features.build import FoldState, build_features, panel
from src.features.legacy import LEGACY_FEATURES, legacy_table
from src.models import zoo
from src.models.split import Window, folds, test_window

G = CFG["gates"]
KEYS = ["date", "community_area"]


@dataclass
class Data:
    daily: pd.DataFrame
    weather: pd.DataFrame
    adjacency: pd.DataFrame

    def table(self, horizon: int) -> pd.DataFrame:
        """New features plus the legacy inputs that do not already exist under the same name."""
        x = build_features(self.daily, self.weather, self.adjacency, horizon, with_candidates=True)
        old = legacy_table(self.daily, self.weather, horizon)
        old = old[KEYS + [c for c in LEGACY_FEATURES if c not in x]]
        out = x.merge(old, on=KEYS, how="left", validate="one_to_one")
        if out[LEGACY_FEATURES].isna().to_numpy().any():
            raise ValueError("Legacy features are missing for some rows.")
        return out

    def window(self, x: pd.DataFrame, w: Window) -> tuple[FoldState, pd.DataFrame, pd.DataFrame]:
        state = FoldState.fit(self.daily, self.weather, w.train_end)
        return state, *w.split(state.apply(x[x["date"] <= w.val_end]))


def _fit(name, params, train, horizon, data: Data, state: FoldState) -> tuple[zoo.Fitted, float]:
    t = time.perf_counter()
    f = zoo.fit(name, params.get(name, {}), train, horizon, counts=panel(data.daily), threshold=state.threshold)
    return f, time.perf_counter() - t


def _predictions(name: str, f: zoo.Fitted, val: pd.DataFrame, fold: str) -> pd.DataFrame:
    return pd.concat([val[KEYS + ["crime_count", "high_crime_day", "threshold"]], f.predict(val)], axis=1).assign(model=name, fold=fold)


def cross_validate(data: Data, x: pd.DataFrame, horizon: int, params: dict) -> pd.DataFrame:
    out = []
    for w in folds(horizon):
        state, train, val = data.window(x, w)
        for name in zoo.MODELS:
            f, seconds = _fit(name, params, train, horizon, data, state)
            out.append(_predictions(name, f, val, w.name).assign(fit_seconds=seconds))
    return pd.concat(out, ignore_index=True)


def select(oof: pd.DataFrame) -> dict:
    """Applies the rule in config.gates to the out-of-fold predictions of one horizon."""
    models = {}
    for name, g in oof.groupby("model"):
        cal = Platt.fit(g["p"], g["high_crime_day"])
        threshold, worst = pick_threshold(cal(g["p"]), g["high_crime_day"], g["fold"])
        by_fold = {k: float(average_precision_score(v["high_crime_day"], v["p"])) for k, v in g.groupby("fold")}
        models[name] = {"cv_pr_auc": float(np.mean(list(by_fold.values()))), "cv_pr_auc_by_fold": by_fold,
                        "calibration": {"slope": cal.slope, "intercept": cal.intercept}, "threshold": threshold,
                        "worst_class_recall": worst, "qualified": threshold is not None}
    ranked = sorted((m for m in models if models[m]["qualified"]), key=lambda m: -models[m]["cv_pr_auc"])
    if not ranked:
        raise RuntimeError(f"No model keeps both class recalls at {G['min_class_recall']} in every fold.")
    served = [m for m in ranked if m in G["serving_models"]]
    if not served:
        raise RuntimeError("No qualifying model supports exact explanations, so none can be served.")
    return {"champion": ranked[0], "served": served[0], "models": models}


def cv_metrics(oof: pd.DataFrame, choice: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold metrics. Probabilities are uncalibrated here: the calibrator saw these rows."""
    cls, cnt = [], []
    for (name, fold), g in oof.groupby(["model", "fold"]):
        c = choice["models"][name]
        raw = g["p"].to_numpy()
        m = metrics.classification(g["high_crime_day"], raw, None)
        if c["threshold"] is not None:
            y, p = g["high_crime_day"], Platt(**c["calibration"])(raw)
            t = metrics.classification(y, p, c["threshold"])
            m |= {k: t[k] for k in ("f1", "mcc", "precision", "recall_pos", "recall_neg", "threshold")}
        cls.append({"model": name, "split": fold, **m, "fit_seconds": g["fit_seconds"].iloc[0], "latency_ms": np.nan})
        if g["mu"].notna().all():
            cnt.append({"model": name, "split": fold, **metrics.counts(g["crime_count"], g["mu"])})
    return pd.DataFrame(cls), pd.DataFrame(cnt)


def _latency_ms(f: zoo.Fitted, val: pd.DataFrame) -> float:
    """Median time to score all areas for one day."""
    day = val[val["date"] == val["date"].min()]
    times = []
    for _ in range(CFG["evaluation"]["latency_repeats"]):
        t = time.perf_counter()
        f.predict(day)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000)


def score_test(data: Data, x: pd.DataFrame, horizon: int, params: dict, choice: dict
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, FoldState]:
    """Returns predictions, classification metrics, count metrics, fitted models, fold state."""
    w = test_window(horizon)
    state, train, val = data.window(x, w)
    preds, cls, cnt, fitted = [], [], [], {}
    for name in zoo.MODELS:
        f, seconds = _fit(name, params, train, horizon, data, state)
        c = choice["models"][name]
        p = _predictions(name, f, val, w.name)
        p["p_raw"], p["p"] = p["p"], Platt(**c["calibration"])(p["p"])
        years = {"test": p} | {f"test_{y}": g for y, g in p.groupby(p["date"].dt.year)}
        for split, g in years.items():
            cls.append({"model": name, "split": split, **metrics.classification(g["high_crime_day"], g["p"], c["threshold"]),
                        "fit_seconds": seconds, "latency_ms": _latency_ms(f, val) if split == "test" else np.nan})
            if g["mu"].notna().all():
                cnt.append({"model": name, "split": split, **metrics.counts(g["crime_count"], g["mu"])})
        preds.append(p)
        fitted[name] = f
    return pd.concat(preds, ignore_index=True), pd.DataFrame(cls), pd.DataFrame(cnt), fitted, state


def gate(preds: pd.DataFrame, choice: dict) -> dict:
    """Success gate, plus the comparison with the no-ML formula and a noise reference."""
    p = {m: g.reset_index(drop=True) for m, g in preds.groupby("model")}
    y, dates = p["legacy_rf"]["high_crime_day"], p["legacy_rf"]["date"]
    out = {}
    for role in ("champion", "served"):
        new = choice[role]
        versus = {ref: paired_delta(y, p[new]["p"], p[ref]["p"], dates) for ref in ("legacy_rf", "poisson_window") if ref != new}
        gain = versus["legacy_rf"]["pr_auc"]
        out[role] = {"model": new, "versus": versus,
                     "passed": gain["delta"] >= G["min_test_pr_auc_gain"] and gain["ci_low"] > 0}
    return out | {"noise_reference": noise_reference(p["lightgbm_count"])}


def noise_reference(g: pd.DataFrame) -> dict:
    """Scores the count model would get on days drawn from its own predicted distribution.
    Real scores near these mean that random daily variation explains most of the error.
    Not an upper bound: a model with better rates can score higher."""
    rng = np.random.default_rng(CFG["seed"])
    r = 1 / np.maximum(g["alpha"].to_numpy(), 1e-6)
    lam = rng.gamma(r, g["mu"].to_numpy() / r, (CFG["evaluation"]["noise_draws"], len(g)))
    y = rng.poisson(lam) > g["threshold"].to_numpy()
    s = [metrics.classification(v, g["p_raw"], None) for v in y]
    return {k: float(np.mean([v[k] for v in s])) for k in ("roc_auc", "pr_auc")}
