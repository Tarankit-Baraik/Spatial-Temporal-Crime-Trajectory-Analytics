"""Pipeline stages, in order. Each reads files the previous ones wrote, so a single
stage can be rerun alone. Results for the app go to artifacts/ (see src.artifacts)."""
import json
import subprocess
import time
from datetime import datetime, timezone

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src.artifacts import CONTRACT, load, save, validate_all
from src.config import (CFG, DATA_INTERIM, DATA_PROCESSED, FEATURES, MODELS_DIR, ROOT, TARGET_PERCENTILE, TEST_YEARS,
                        TRAIN_YEARS)
from src.data import quality
from src.data.snapshot import RAW_FILES, snapshot_id, verify_snapshot
from src.evaluation import errors, spatial
from src.evaluation.ablation import run_ablation
from src.evaluation.calibration import Platt
from src.evaluation.explain import explain, weather_dependence
from src.evaluation.insights import ageing, model_checks, weather_effects
from src.evaluation.metrics import curves
from src.features.legacy import LEGACY_FEATURES, legacy_table
from src.features.spatial_features import CRIME_CATEGORY_MAP, add_crime_category, aggregate_daily_crime
from src.features.spatial_lags import area_polygons, build_adjacency
from src.features.temporal_features import SEASON_BY_MONTH
from src.models import train, zoo
from src.models.predict import Bundle
from src.models.split import folds, test_window
from src.models.tune import tune
from src.preprocessing import clean_crime_data, clean_weather_data

HORIZONS, SERVING = CFG["horizons"], CFG["serving_horizon"]
CRIME_CLEAN = DATA_INTERIM / "crime_cleaned.parquet"
DAILY, WEATHER = DATA_PROCESSED / "daily.parquet", DATA_PROCESSED / "weather.parquet"


def _boundaries() -> dict:
    return json.loads(RAW_FILES["boundaries"].read_text(encoding="utf8"))


def load_data() -> train.Data:
    for p in (DAILY, WEATHER):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run the 'clean' stage first.")
    return train.Data(pd.read_parquet(DAILY), pd.read_parquet(WEATHER), build_adjacency(_boundaries()))


def _tagged(frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([f.assign(horizon=h) for h, f in frames.items()], ignore_index=True)


def clean() -> None:
    verify_snapshot()
    raw = pd.read_parquet(RAW_FILES["crime"])
    crime, audit = clean_crime_data(raw)
    crime = crime.reset_index(drop=True)
    raw_weather = pd.read_parquet(RAW_FILES["weather"])
    weather, weather_audit = clean_weather_data(raw_weather)
    weather["date"] = pd.to_datetime(weather["date"])
    weather = weather[["date", "TMAX", "TMIN", "PRCP", "SNOW", "AWND"]].sort_values("date")
    if weather.isna().to_numpy().any():
        raise ValueError(f"Weather has missing values: {weather.isna().sum().to_dict()}")

    daily = aggregate_daily_crime(add_crime_category(crime))
    if int(daily["crime_count"].sum()) != len(crime):
        raise ValueError("Daily counts do not add up to the number of cleaned incidents.")
    # A true zero is a day without crime in one area. A day without crime citywide is missing data.
    empty_days = daily.groupby("date")["crime_count"].sum().eq(0)
    if empty_days.any():
        raise ValueError(f"No incidents citywide on {int(empty_days.sum())} days: the raw feed has a gap.")
    for d in (DATA_INTERIM, DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)
    crime.to_parquet(CRIME_CLEAN, index=False)
    daily.to_parquet(DAILY, index=False)
    weather.to_parquet(WEATHER, index=False)
    (DATA_PROCESSED / "audit.json").write_text(json.dumps({
        "crime": audit, "weather": {k: v for k, v in weather_audit.items()},
        "zero_crime_area_days": int((daily["crime_count"] == 0).sum()), "area_days": len(daily),
        "raw_profile": quality.profile(raw), "clean_profile": quality.profile(crime)}, default=str), encoding="utf8")


def baseline() -> None:
    """Rebuilds the original Random Forest from src/ and compares it with the published numbers."""
    data, expected = load_data(), CFG["gates"]["baseline_expected"]
    x = legacy_table(data.daily, data.weather)
    year = x["date"].dt.year
    fit_rows = data.daily[data.daily["date"].dt.year.isin(TRAIN_YEARS)]
    threshold = fit_rows.groupby("community_area")["crime_count"].quantile(TARGET_PERCENTILE)
    x["high_crime_day"] = (x["crime_count"] > x["community_area"].map(threshold)).astype(int)
    model = zoo.fit("legacy_rf", {}, x[year.isin(TRAIN_YEARS)], 1)
    test = x[year.isin(TEST_YEARS)]
    p = model.predict(test)["p"]
    got = {"rows": len(x), "test_roc_auc": roc_auc_score(test["high_crime_day"], p),
           "test_f1": f1_score(test["high_crime_day"], p >= 0.5)}
    passed = expected is None or (got["rows"] == expected["rows"] and all(
        abs(got[k] - expected[k]) <= CFG["gates"]["baseline_tolerance"] for k in ("test_roc_auc", "test_f1")))
    save("baseline.json", {"expected": expected or {}, "reproduced": got, "passed": passed, "features": LEGACY_FEATURES})
    if not passed:
        raise RuntimeError(f"Baseline not reproduced. Expected {expected}, got {got}.")


def explore() -> None:
    data = load_data()
    save("history.parquet", data.daily[CONTRACT["history.parquet"]].astype(
        {c: "int16" for c in CONTRACT["history.parquet"] if c != "date"}))
    save("weather.parquet", data.weather)
    save("adjacency.json", {"areas": data.adjacency.index.tolist(), "matrix": data.adjacency.to_numpy()})

    w = test_window(SERVING)
    state, fit_rows, test_rows = data.window(data.table(SERVING), w)
    x = pd.concat([fit_rows, test_rows], ignore_index=True)
    x["split"] = np.select([x["date"] <= state.threshold_end, x["date"] <= state.train_end], ["train", "validation"], "test")
    x["season"] = x["date"].dt.month.map(SEASON_BY_MONTH)
    audit = json.loads((DATA_PROCESSED / "audit.json").read_text(encoding="utf8"))
    high = data.daily["crime_count"] > data.daily["community_area"].map(state.threshold)
    save("data_quality.json", {
        "cleaning_audit": {k: audit[k] for k in ("crime", "weather", "zero_crime_area_days", "area_days")},
        "raw_profile": audit["raw_profile"], "clean_profile": audit["clean_profile"], "outliers": quality.outlier_limits(data.daily),
        "target_rate_by_year": high.groupby(data.daily["date"].dt.year).mean().to_dict()})
    save("drift.parquet", quality.drift_table(fit_rows, test_rows))
    save("split_summary.parquet", quality.split_summary(x))

    e, seed = CFG["export"], CFG["seed"]
    sample = x.sample(min(e["sample_rows"], len(x)), random_state=seed).sort_values(["date", "community_area"])
    save("feature_sample.parquet", sample[["date", "community_area", "crime_count", "high_crime_day", "split", "season"] + FEATURES])
    corr = x[["crime_count", "high_crime_day"] + FEATURES].corr("spearman")
    save("correlation.parquet", corr.rename_axis(index="feature_a", columns="feature_b").stack().rename("spearman").reset_index())
    projection, pca = spatial.project(sample.sample(min(e["tsne_rows"], len(sample)), random_state=seed))
    save("projection.parquet", projection)
    save("pca.json", pca)

    monthly, cluster, silhouette, clusters = spatial.trajectories(data.daily)
    save("area_monthly.parquet", monthly)
    yearly = data.daily.groupby(["community_area", data.daily["date"].dt.year])["crime_count"].sum().unstack()
    weights = data.adjacency.to_numpy(float)
    weights = weights / weights.sum(1, keepdims=True)
    level = spatial.moran(np.log1p(yearly.sum(axis=1)).to_numpy(), weights)
    change = 100 * (yearly.iloc[:, -1] / yearly.iloc[:, 0] - 1)
    growth = spatial.moran(change.to_numpy(), weights)
    geo, polys = _boundaries(), area_polygons(_boundaries())
    spelling = {"Mckinley Park": "McKinley Park", "Ohare": "O'Hare"}      # str.title() gets these two wrong
    names = {int(float(f["properties"]["area_num_1"])): spelling.get(n := f["properties"]["community"].title(), n)
             for f in geo["features"]}
    save("areas.parquet", pd.DataFrame({
        "community_area": yearly.index, "name": yearly.index.map(names), "total": yearly.sum(axis=1).to_numpy(),
        "last_year": yearly.iloc[:, -1].to_numpy(), "change_pct": change.to_numpy(), "cluster": cluster.loc[yearly.index].to_numpy(),
        "lisa": level["label"], "local_i": level["local"], "p_value": level["local_p"], "lisa_change": growth["label"],
        "threshold": state.threshold.loc[yearly.index].to_numpy()}))
    save("spatial.json", {"global_moran": {"level": {k: level[k] for k in ("i", "p")}, "change": {k: growth[k] for k in ("i", "p")}},
                          "clusters": clusters, "silhouette": silhouette})
    from shapely.geometry import mapping
    tol = CFG["spatial"]["simplify_deg"]
    save("community_areas.geojson", {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": a, "properties": {"community_area": a, "name": names[a]},
         "geometry": json.loads(json.dumps(mapping(p.simplify(tol))), parse_float=lambda v: round(float(v), 5))}
        for a, p in sorted(polys.items())]})


def tuning() -> None:
    data = load_data()
    horizon = CFG["tuning"]["horizon"]
    x = data.table(horizon)
    frames = [data.window(x, w)[1:] for w in folds(horizon)]
    params, history, importance = {}, [], {}
    for name in zoo.TUNED:
        t = time.time()
        params[name], trials, importance[name] = tune(name, frames)
        history.append(trials)
        print(f"  {name}: {len(trials)} trials, best CV PR-AUC {trials['value'].max():.4f}, {time.time() - t:.0f}s", flush=True)
    save("tuning.json", {"horizon": horizon, "best_params": params, "importance": importance})
    save("tuning_trials.parquet", pd.concat(history, ignore_index=True))


def benchmark() -> None:
    data, params = load_data(), load("tuning.json")["best_params"]
    tables, choices, cls, cnt = {}, {}, [], []
    for h in HORIZONS:
        tables[h] = data.table(h)
        oof = train.cross_validate(data, tables[h], h, params)
        oof.to_parquet(DATA_PROCESSED / f"oof_h{h}.parquet", index=False)
        choices[h] = train.select(oof)
        for part, m in zip((cls, cnt), train.cv_metrics(oof, choices[h])):
            part.append(m.assign(horizon=h))
        print(f"  horizon {h}: champion {choices[h]['champion']}, served {choices[h]['served']}", flush=True)
    # Written before any test row is scored.
    save("selection.json", {"rule": {k: CFG["gates"][k] for k in ("min_class_recall", "selection_metric", "serving_models")},
                            "horizons": choices})
    results = {}
    for h in HORIZONS:
        preds, c, n, fitted, state = train.score_test(data, tables[h], h, params, choices[h])
        preds.to_parquet(DATA_PROCESSED / f"test_h{h}.parquet", index=False)
        cls.append(c.assign(horizon=h))
        cnt.append(n.assign(horizon=h))
        results[h] = train.gate(preds, choices[h])
        if h == SERVING:
            oof = pd.read_parquet(DATA_PROCESSED / f"oof_h{h}.parquet")
            count = {k: v[v["model"] == "lightgbm_count"] for k, v in (("oof", oof), ("test", preds))}
            interval = errors.conformal(count["oof"], count["test"])
            save("intervals.json", interval)
            served = choices[h]["models"][choices[h]["served"]]
            Bundle(classifier=fitted[choices[h]["served"]], count_model=fitted["lightgbm_count"],
                   calibrator=Platt(**served["calibration"]), threshold=served["threshold"], interval_quantile=interval["quantile"],
                   state=state, horizon=h, version=f"{choices[h]['served']}-h{h}-{snapshot_id(verify_snapshot())}").save()
    save("benchmark.parquet", pd.concat(cls, ignore_index=True))
    save("count_benchmark.parquet", pd.concat(cnt, ignore_index=True))
    save("gate.json", {"horizons": results})


def ablation() -> None:
    data, params = load_data(), load("tuning.json")["best_params"]["lightgbm"]
    save("ablation.parquet", pd.concat([run_ablation(data, data.table(h), h, params) for h in HORIZONS], ignore_index=True))


def diagnose() -> None:
    from src.models.predict import load_bundle
    choices = load("selection.json")["horizons"]
    out = {k: {} for k in ("curves", "threshold_counts", "segments", "month_weekday", "daily_forecast",
                           "residual_hist", "residual_qq", "residual_sample")}
    for h in HORIZONS:
        preds = pd.read_parquet(DATA_PROCESSED / f"test_h{h}.parquet")
        thresholds = {m: v["threshold"] for m, v in choices[str(h)]["models"].items()}
        out["curves"][h] = pd.concat([curves(g["high_crime_day"], g["p"]).assign(model=m) for m, g in preds.groupby("model")])
        out["threshold_counts"][h] = errors.threshold_counts(preds)
        out["segments"][h] = errors.segments(preds, thresholds)
        out["month_weekday"][h] = errors.month_weekday(preds, thresholds)
        out["daily_forecast"][h] = errors.daily_forecast(preds)
        out["residual_hist"][h], out["residual_qq"][h], out["residual_sample"][h] = errors.residuals(preds)
    for name, frames in out.items():
        save(f"{name}.parquet", _tagged(frames))

    data, b = load_data(), load_bundle()
    save("weather_check.json", weather_dependence(b, data, test_window(b.horizon).val_start))
    x = data.table(b.horizon)
    test = b.state.apply(x[x["date"] >= test_window(b.horizon).val_start])
    overall, sample, rows = explain(b.classifier, b.calibrator, test)
    save("shap_global.parquet", overall)
    save("shap_sample.parquet", sample)
    save("shap_rows.parquet", rows)


def insights() -> None:
    con = duckdb.connect(config={"threads": 1})      # several threads break ties at random, so two runs would differ
    con.register("category", pd.DataFrame([(t, c) for c, ts in CRIME_CATEGORY_MAP.items() for t in ts],
                                          columns=["primary_type", "crime_category"]))
    con.execute(f"""CREATE VIEW crime AS SELECT c.*, coalesce(m.crime_category, 'OTHER') AS crime_category
                    FROM read_parquet('{CRIME_CLEAN.as_posix()}') c LEFT JOIN category m USING (primary_type)""")
    save("kpis.json", {q.stem: con.execute(q.read_text(encoding="utf8")).df().to_dict("records")
                       for q in sorted((ROOT / "sql").glob("*.sql"))})
    con.close()

    data = load_data()
    effects, areas = weather_effects(data.daily, data.weather)
    save("weather_effects.json", effects)
    save("weather_areas.parquet", areas)
    oof, test = (pd.read_parquet(DATA_PROCESSED / f"{k}_h{SERVING}.parquet") for k in ("oof", "test"))
    save("ageing.parquet", ageing(test))
    save("model_checks.json", model_checks(oof, test, load("selection.json")["horizons"][str(SERVING)]))


def finalize() -> None:
    from src.models.predict import load_bundle
    b = load_bundle()

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    save("meta.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "snapshot_id": snapshot_id(verify_snapshot()),
        "snapshot": verify_snapshot(), "data_through": CFG["scope"]["end_date"],
        "git_commit": git("rev-parse", "--short", "HEAD") or None, "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "config.yaml")),
        "model_version": b.version, "synthetic": CFG["paths"]["data"] != "data",
        "serving": {"model": b.classifier.name, "horizon": b.horizon, "threshold": b.threshold,
                    "trained_through": b.state.train_end, "threshold_window_end": b.state.threshold_end,
                    "shap_unit": "log expected count" if b.classifier.name == "lightgbm_count" else "log-odds"}})
    mb = validate_all()
    print(f"  {mb:.1f} MB of artifacts, model file {sum(p.stat().st_size for p in MODELS_DIR.glob('served_model.joblib')) / 1e6:.1f} MB")


STAGES = {"clean": clean, "baseline": baseline, "explore": explore, "tune": tuning, "benchmark": benchmark,
          "ablation": ablation, "diagnose": diagnose, "insights": insights, "finalize": finalize}


def run(stages: list[str]) -> None:
    for s in stages:
        t = time.time()
        print(f"[{s}]", flush=True)
        STAGES[s]()
        print(f"[{s}] done in {time.time() - t:.0f}s", flush=True)
