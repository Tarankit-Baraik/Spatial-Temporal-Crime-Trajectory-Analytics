"""Reads, writes and validates artifacts/. The pipeline is the only writer and the
app is the only reader, so this contract is the boundary between them."""
import json
import math

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, CFG

# file -> required top-level keys (JSON) or columns (Parquet)
CONTRACT: dict[str, list[str]] = {
    "meta.json": ["generated_at", "snapshot_id", "data_through", "git_commit", "model_version", "serving"],
    "baseline.json": ["expected", "reproduced", "passed"],
    "kpis.json": ["yearly_totals", "category_by_year", "top_areas", "hour_by_weekday", "month_start_effect", "monthly_trend",
                  "offence_types", "outcome_by_year", "locations", "hour_by_category", "month_by_category", "center_by_year", "area_profiles"],
    "data_quality.json": ["cleaning_audit", "raw_profile", "clean_profile", "outliers", "target_rate_by_year"],
    "drift.parquet": ["feature", "group", "psi", "ks", "train_mean", "test_mean"],
    "split_summary.parquet": ["feature", "split", "mean", "std", "p05", "p50", "p95"],
    "feature_sample.parquet": ["date", "community_area", "crime_count", "high_crime_day", "split", "season"],
    "correlation.parquet": ["feature_a", "feature_b", "spearman"],
    "projection.parquet": ["method", "x", "y", "high_crime_day", "community_area", "season"],
    "pca.json": ["explained", "loadings"],
    "areas.parquet": ["community_area", "name", "total", "cluster", "lisa", "local_i", "p_value", "change_pct"],
    "area_monthly.parquet": ["community_area", "month", "crime_count", "relative"],
    "spatial.json": ["global_moran", "clusters", "silhouette"],
    "community_areas.geojson": ["features"],
    "tuning_trials.parquet": ["model", "trial", "value", "best_so_far"],
    "tuning.json": ["best_params", "importance"],
    "selection.json": ["rule", "horizons"],
    "benchmark.parquet": ["horizon", "model", "split", "roc_auc", "pr_auc", "f1", "mcc", "brier", "log_loss", "ece",
                          "fit_seconds", "latency_ms"],
    "count_benchmark.parquet": ["horizon", "model", "split", "mae", "rmse", "r2", "poisson_deviance", "wape"],
    "gate.json": ["horizons"],
    "curves.parquet": ["horizon", "model", "curve", "x", "y"],
    "threshold_counts.parquet": ["horizon", "model", "year", "threshold", "tn", "fp", "fn", "tp"],
    "daily_forecast.parquet": ["horizon", "model", "date", "actual", "predicted"],
    "ablation.parquet": ["horizon", "kind", "step", "pr_auc", "roc_auc", "delta", "ci_low", "ci_high"],
    "segments.parquet": ["horizon", "model", "segment", "value", "n", "roc_auc", "brier", "fp_rate", "fn_rate"],
    "month_weekday.parquet": ["horizon", "model", "month", "weekday", "error_rate"],
    "residual_hist.parquet": ["horizon", "model", "left", "right", "count"],
    "residual_qq.parquet": ["horizon", "model", "theoretical", "observed"],
    "residual_sample.parquet": ["horizon", "model", "predicted", "residual", "volume"],
    "intervals.json": ["target", "quantile", "coverage"],
    "weather_check.json": ["recorded", "seasonal_average", "change"],
    "weather_effects.json": ["temperature", "conditions", "correlation", "by_season", "curve", "extreme_days", "holidays"],
    "weather_areas.parquet": ["community_area", "effect_pct", "ci_low", "ci_high", "spearman"],
    "ageing.parquet": ["model", "quarter", "positive_rate", "mean_probability", "roc_auc", "pr_auc"],
    "model_checks.json": ["agreement", "average_of_models", "cutoffs"],
    "shap_global.parquet": ["feature", "group", "mean_abs_shap", "permutation_pr_auc_drop"],
    "shap_sample.parquet": ["row", "feature", "value", "shap"],
    "shap_rows.parquet": ["row", "date", "community_area", "probability", "actual", "base"],
    "history.parquet": ["date", "community_area", "crime_count", "violent_crime_count", "property_crime_count",
                        "drug_crime_count"],
    "weather.parquet": ["date", "TMAX", "TMIN", "PRCP", "SNOW", "AWND"],
    "adjacency.json": ["areas", "matrix"],
}
UNIT_INTERVAL = ("probability", "roc_auc", "pr_auc", "brier", "f1", "fp_rate", "fn_rate", "error_rate")


def _clean(o):
    """Plain JSON types; NaN and infinity become null."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.Timestamp):
        return o.date().isoformat()
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def save(name: str, obj) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS_DIR / name
    if name.endswith(".parquet"):
        obj.astype({c: "float32" for c in obj.select_dtypes("float64").columns}).to_parquet(
            path, index=False, compression="zstd")
    else:
        path.write_text(json.dumps(_clean(obj), allow_nan=False, indent=None if name.endswith("geojson") else 1),
                        encoding="utf8")
    _check(name)


def load(name: str):
    path = ARTIFACTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.cli run` to build the artifacts.")
    return pd.read_parquet(path) if name.endswith(".parquet") else json.loads(path.read_text(encoding="utf8"))


def _check(name: str) -> None:
    data = load(name)
    missing = [k for k in CONTRACT[name] if k not in data]
    if missing:
        raise ValueError(f"{name} is missing {missing}")
    if len(data) == 0:
        raise ValueError(f"{name} is empty")
    if name.endswith(".parquet"):
        for c in UNIT_INTERVAL:
            if c in data and not data[c].dropna().between(0, 1).all():
                raise ValueError(f"{name}: '{c}' outside [0, 1]")


def validate_all() -> float:
    """Checks every artifact and the total size. Returns megabytes."""
    for name in CONTRACT:
        _check(name)
    mb = sum(p.stat().st_size for p in ARTIFACTS_DIR.iterdir()) / 1e6
    if mb > CFG["export"]["max_total_mb"]:
        raise ValueError(f"Artifacts total {mb:.1f} MB, limit {CFG['export']['max_total_mb']} MB.")
    return mb
