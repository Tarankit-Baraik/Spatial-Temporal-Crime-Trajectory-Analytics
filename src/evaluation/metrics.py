"""Metric definitions shared by cross-validation, the test evaluation and the app artifacts."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss, matthews_corrcoef,
                             mean_absolute_error, mean_poisson_deviance, precision_recall_curve, precision_score,
                             r2_score, roc_auc_score, roc_curve)

from src.config import CFG
from src.evaluation.calibration import class_recalls


def _bins(p: np.ndarray, bins: int) -> np.ndarray:
    return np.array_split(np.argsort(p, kind="stable"), bins)


def ece(y, p, bins: int = CFG["evaluation"]["calibration_bins"]) -> float:
    """Expected calibration error over equal-sized bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in _bins(p, bins) if len(b)) / len(y))


def lift_at(y, p, share: float = 0.1) -> float:
    """Positive rate in the top `share` of scores divided by the overall rate."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    top = np.argsort(-p, kind="stable")[:max(int(len(y) * share), 1)]
    return float(y[top].mean() / y.mean())


def classification(y, p, threshold: float | None) -> dict:
    """Threshold metrics are NaN when the model has no qualifying threshold."""
    y, p = np.asarray(y).astype(int), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    out = {"n": len(y), "positive_rate": y.mean(), "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p), "ece": ece(y, p), "lift_top10": lift_at(y, p),
           "threshold": threshold}
    if threshold is None:
        return out | dict.fromkeys(("f1", "mcc", "precision", "recall_pos", "recall_neg"), np.nan)
    pred = p >= threshold
    neg, pos = class_recalls(y, pred)
    return out | {"f1": f1_score(y, pred), "mcc": matthews_corrcoef(y, pred),
                  "precision": precision_score(y, pred, zero_division=0), "recall_pos": pos, "recall_neg": neg}


def counts(n, mu) -> dict:
    """WAPE replaces MAPE, which is undefined on days with zero crimes."""
    n, mu = np.asarray(n, float), np.maximum(np.asarray(mu, float), 1e-3)
    return {"mae": mean_absolute_error(n, mu), "rmse": float(np.sqrt(((n - mu) ** 2).mean())), "r2": r2_score(n, mu),
            "poisson_deviance": mean_poisson_deviance(n, mu), "wape": float(np.abs(n - mu).sum() / n.sum()),
            "bias": float((mu - n).mean())}


def curves(y, p, points: int = CFG["export"]["curve_points"]) -> pd.DataFrame:
    """ROC, PR, calibration, cumulative gains and lift, thinned for plotting."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)

    def thin(x, v):
        i = np.unique(np.linspace(0, len(x) - 1, points).astype(int))
        return np.asarray(x)[i], np.asarray(v)[i]

    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    order = np.argsort(-p, kind="stable")
    share, gain = np.arange(1, len(y) + 1) / len(y), np.cumsum(y[order]) / y.sum()
    b = _bins(p, CFG["evaluation"]["calibration_bins"])
    parts = {"roc": thin(fpr, tpr), "pr": thin(recall[:-1], precision[:-1]), "gains": thin(share, gain),
             "lift": thin(share[len(y) // 100:], (gain / share)[len(y) // 100:]),
             "calibration": (np.array([p[i].mean() for i in b]), np.array([y[i].mean() for i in b]))}
    return pd.concat([pd.DataFrame({"curve": k, "x": x, "y": v}) for k, (x, v) in parts.items()], ignore_index=True)
