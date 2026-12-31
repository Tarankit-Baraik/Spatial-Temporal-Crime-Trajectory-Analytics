"""Paired block bootstrap. Whole weeks are resampled, because all 77 areas share the
same day and neighboring days are alike; resampling rows would give intervals that
are far too narrow. Both models are scored on the same resampled weeks."""
import numpy as np
import pandas as pd

from src.config import CFG

B = CFG["evaluation"]["bootstrap"]


class _Ranked:
    """Scores sorted once, so each resample needs only cumulative sums."""

    def __init__(self, y, p):
        p = np.asarray(p, float)
        self.order = np.argsort(-p, kind="stable")
        self.y = np.asarray(y, float)[self.order]
        s = p[self.order]
        self.ends = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)    # last row of each tie group

    def __call__(self, weight: np.ndarray) -> tuple[float, float]:
        w = weight[self.order]
        tp, fp = np.cumsum(w * self.y)[self.ends], np.cumsum(w * (1 - self.y))[self.ends]
        recall, precision = tp / tp[-1], tp / np.maximum(tp + fp, 1e-12)
        ap = float((np.diff(recall, prepend=0.0) * precision).sum())
        auc = float(np.trapezoid(np.append(0.0, recall), np.append(0.0, fp / fp[-1])))
        return ap, auc


def weighted_scores(y, p, weight) -> tuple[float, float]:
    """(PR-AUC, ROC-AUC) with row weights; matches scikit-learn."""
    return _Ranked(y, p)(np.asarray(weight, float))


def paired_delta(y, p_new, p_old, dates) -> dict:
    """Difference new - old in PR-AUC and ROC-AUC with a percentile confidence interval."""
    days = (pd.to_datetime(pd.Series(np.asarray(dates))) - pd.Timestamp(np.min(np.asarray(dates)))).dt.days.to_numpy()
    block = days // B["block_days"]
    n_blocks = block.max() + 1
    new, old, rng = _Ranked(y, p_new), _Ranked(y, p_old), np.random.default_rng(CFG["seed"])
    ones = np.ones(len(block))
    draws = np.empty((B["n_resamples"], 2))
    for i in range(B["n_resamples"]):
        w = np.bincount(rng.integers(0, n_blocks, n_blocks), minlength=n_blocks)[block].astype(float)
        draws[i] = np.subtract(new(w), old(w))
    lo, hi = np.quantile(draws, [B["alpha"] / 2, 1 - B["alpha"] / 2], axis=0)
    point = np.subtract(new(ones), old(ones))
    return {m: {"delta": float(point[k]), "ci_low": float(lo[k]), "ci_high": float(hi[k])}
            for k, m in enumerate(("pr_auc", "roc_auc"))}
