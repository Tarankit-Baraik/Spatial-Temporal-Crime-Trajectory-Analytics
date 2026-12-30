"""Probability calibration and operating-threshold choice. Both are learned from
out-of-fold predictions, never from the test years."""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import CFG


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass(frozen=True)
class Platt:
    """Two-parameter logistic recalibration. Monotone, so ranking metrics do not change."""
    slope: float
    intercept: float

    @classmethod
    def fit(cls, p, y) -> "Platt":
        p = np.asarray(p, float)
        if len(np.unique(p)) < 10:    # near-constant predictor: only the base rate can be corrected
            return cls(0.0, float(_logit(np.mean(y))))
        m = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y)
        if m.coef_[0, 0] <= 0:
            raise ValueError("Calibration slope is not positive: the model ranks worse than chance.")
        return cls(float(m.coef_[0, 0]), float(m.intercept_[0]))

    def __call__(self, p) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.slope * _logit(p) + self.intercept)))


def class_recalls(y, pred) -> tuple[float, float]:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return float((~pred[~y]).mean()), float(pred[y].mean())


def pick_threshold(p, y, fold) -> tuple[float | None, float]:
    """Highest F1 among thresholds where both class recalls reach the floor in every
    fold. Returns (threshold, worst recall at that threshold). When no threshold
    qualifies, returns (None, best worst-recall that was reachable)."""
    p, y, fold = np.asarray(p, float), np.asarray(y).astype(bool), np.asarray(fold)
    floor = CFG["gates"]["min_class_recall"]
    best, best_f1, best_worst, reachable = None, -1.0, 0.0, 0.0
    in_fold = [fold == k for k in np.unique(fold)]
    for t in np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197))):
        pred = p >= t
        worst = min(min(class_recalls(y[k], pred[k])) for k in in_fold)
        reachable = max(reachable, worst)
        f1 = 2 * (pred & y).sum() / max(pred.sum() + y.sum(), 1)
        if worst >= floor and f1 > best_f1:
            best, best_f1, best_worst = float(t), f1, worst
    return (best, best_worst) if best is not None else (None, reachable)
