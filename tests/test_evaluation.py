"""Metric math, calibration, the selection rule and drift statistics."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.quality import psi
from src.evaluation import metrics
from src.evaluation.bootstrap import paired_delta, weighted_scores
from src.evaluation.calibration import Platt, pick_threshold
from src.evaluation.errors import conformal, volume_tier
from src.evaluation.spatial import moran
from src.models import train
from src.models.zoo import dispersion, nb_exceeds

RNG = np.random.default_rng(1)
P = RNG.beta(2, 5, 4000)
Y = (RNG.random(4000) < P).astype(int)


@pytest.mark.parametrize("scores", [P, P.round(1)], ids=["unique", "ties"])
def test_weighted_scores_match_sklearn(scores):
    w = RNG.integers(0, 4, len(Y)).astype(float)
    ap, auc = weighted_scores(Y, scores, w)
    assert ap == pytest.approx(average_precision_score(Y, scores, sample_weight=w), abs=1e-9)
    assert auc == pytest.approx(roc_auc_score(Y, scores, sample_weight=w), abs=1e-9)


def test_paired_delta_detects_real_and_absent_gains():
    dates = np.repeat(pd.date_range("2024-01-01", periods=400), 10)
    noise = RNG.random(len(Y))
    better = paired_delta(Y, P, noise, dates)["pr_auc"]
    same = paired_delta(Y, P, P, dates)["pr_auc"]
    assert better["ci_low"] > 0
    assert same["delta"] == same["ci_low"] == same["ci_high"] == 0


def test_platt_repairs_a_shifted_probability():
    shifted = 1 / (1 + np.exp(-(1.7 * np.log(P / (1 - P)) - 1.0)))
    cal = Platt.fit(shifted, Y)
    assert metrics.ece(Y, cal(shifted)) < 0.03 < metrics.ece(Y, shifted)
    assert roc_auc_score(Y, cal(shifted)) == pytest.approx(roc_auc_score(Y, shifted))


def test_selection_rejects_the_degenerate_model(monkeypatch):
    """The original project shipped a model with recalls of 0.999 and 0.001. The rule must refuse it."""
    monkeypatch.setitem(train.G, "min_class_recall", 0.30)
    fold = np.repeat(["a", "b"], 2000)

    def rows(name, p):
        return pd.DataFrame({"model": name, "fold": fold, "p": p, "high_crime_day": Y})
    # Ranks well inside each fold, but every score in fold b sits above every score in fold a,
    # so any single threshold predicts one class for a whole fold.
    split_brain = np.where(fold == "a", P * 0.4, 0.6 + P * 0.4)
    assert pick_threshold(split_brain, Y, fold)[0] is None
    constant = rows("prevalence", np.full(4000, 0.3))
    choice = train.select(pd.concat([rows("lightgbm", split_brain), rows("xgboost", P * 0.9), constant]))
    assert choice["champion"] == choice["served"] == "xgboost"
    assert not choice["models"]["lightgbm"]["qualified"] and not choice["models"]["prevalence"]["qualified"]
    with pytest.raises(RuntimeError, match="class recalls"):
        train.select(constant)


def test_negative_binomial_probability_matches_simulation():
    mu, alpha = 9.0, 0.08
    draws = RNG.poisson(RNG.gamma(1 / alpha, mu * alpha, 200_000))
    assert nb_exceeds([mu], alpha, [11.5])[0] == pytest.approx((draws > 11.5).mean(), abs=0.005)
    assert dispersion(draws, np.full(len(draws), mu)) == pytest.approx(alpha, abs=0.01)


def test_conformal_interval_covers_the_target():
    def sample(n):
        mu = RNG.uniform(1, 20, n)
        return pd.DataFrame({"mu": mu, "alpha": 0.0, "crime_count": RNG.poisson(mu), "threshold": mu,
                             "community_area": np.arange(n) % 9, "date": pd.Timestamp("2024-01-01")})
    result = conformal(sample(6000), sample(6000))
    assert result["coverage"]["all"] == pytest.approx(0.80, abs=0.03)


def test_volume_tier_never_splits_an_area():
    preds = pd.DataFrame({"community_area": np.tile(np.arange(9), 50), "threshold": np.tile([3, 3, 3, 3, 8, 8, 8, 20, 20], 50)})
    tiers = volume_tier(preds).groupby(preds["community_area"])
    assert (tiers.nunique() == 1).all()
    assert tiers.first().value_counts().to_dict() == {"low": 3, "medium": 3, "high": 3}


def test_psi():
    a = pd.Series(RNG.normal(0, 1, 5000))
    assert psi(a, pd.Series(RNG.normal(0, 1, 5000))) < 0.02
    assert psi(a, a + 1) > 0.25
    assert psi(pd.Series([0.0, 1.0] * 500), pd.Series([0.0] * 900 + [1.0] * 100)) > 0.25


def test_moran_finds_a_cluster_and_not_noise():
    n = 36
    w = np.array([[float(abs(i // 6 - j // 6) + abs(i % 6 - j % 6) == 1) for j in range(n)] for i in range(n)])
    w /= w.sum(1, keepdims=True)
    gradient = moran(np.arange(n) // 6 + 0.0, w)
    assert gradient["i"] > 0.5 and gradient["p"] < 0.05
    assert abs(moran(RNG.normal(size=n), w)["i"]) < 0.4


def test_count_metrics_and_curves():
    m = metrics.counts([0, 2, 4], [1, 2, 3])
    assert m["mae"] == pytest.approx(2 / 3) and m["wape"] == pytest.approx(2 / 6)
    c = metrics.curves(Y, P)
    assert set(c["curve"]) == {"roc", "pr", "gains", "lift", "calibration"}
    assert c.loc[c["curve"] != "lift", ["x", "y"]].to_numpy().max() <= 1
