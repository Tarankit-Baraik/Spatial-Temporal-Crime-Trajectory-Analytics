import pandas as pd
import streamlit as st

import charts
import data_access as da

da.page("Model benchmark", "Nine models under the same rules. They were chosen on 2022 and 2023 only, then scored on 2024 and 2025.")
horizon = da.pick_horizon()
bench, counts = da.load("benchmark.parquet"), da.load("count_benchmark.parquet")
bench, counts = bench[bench["horizon"] == horizon], counts[counts["horizon"] == horizon]
choice, gate = da.load("selection.json"), da.load("gate.json")["horizons"][str(horizon)]
picked = choice["horizons"][str(horizon)]
label = charts.MODEL_LABELS

st.header("Scores")
SPLITS = {"test": "Test, 2024 and 2025", "test_2024": "Test, 2024 only", "test_2025": "Test, 2025 only"}
splits = [s for s in SPLITS if s in set(bench["split"])]
split = st.selectbox("Period", splits + sorted(set(bench["split"]) - set(splits)), format_func=lambda s: SPLITS.get(s, f"Validation, {s}"))
table = bench[bench["split"] == split].assign(model=lambda d: d["model"].map(label)).sort_values("pr_auc", ascending=False)
st.dataframe(table[["model", "pr_auc", "roc_auc", "f1", "mcc", "precision", "recall_pos", "recall_neg", "brier", "log_loss", "ece",
                    "lift_top10", "fit_seconds", "latency_ms"]].round(4), hide_index=True)
st.caption("Click a column to sort. latency_ms is the time to score all areas for one day. Higher is better, except for brier, "
           "log_loss, ece and the two time columns. An empty F1 means that no threshold met the recall rule.")
st.write(f"Selection rule: both class recalls at least {choice['rule']['min_class_recall']:.2f} in every validation window, then the "
         f"highest mean PR-AUC. Winner: **{label[picked['champion']]}**. Served model: **{label[picked['served']]}**, the best one "
         "that supports exact explanations.")

rows = [{"comparison": f"{label[v['model']]} vs {label[ref]}", **d["pr_auc"]}
        for v in {gate[r]["model"]: gate[r] for r in ("champion", "served")}.values() for ref, d in v["versus"].items()]
st.plotly_chart(charts.intervals(pd.DataFrame(rows), "comparison", "PR-AUC difference on the test years, with 95% interval"))
st.caption("Intervals resample whole weeks, because area-days in the same week are not independent.")

st.header("Curves")
c = st.columns(2)
KINDS = {"roc": "ROC", "pr": "Precision and recall", "calibration": "Calibration", "gains": "Cumulative gains", "lift": "Lift"}
kind = c[0].selectbox("Curve", list(KINDS), format_func=KINDS.get)
with c[1]:
    models = da.pick_models([m for m in label if m in set(bench["model"])], horizon, label)
curves = da.load("curves.parquet")
rate = float(bench.loc[bench["split"] == "test", "positive_rate"].iloc[0])
st.plotly_chart(charts.curve(curves[curves["horizon"] == horizon], kind, models, rate))

st.header("Stability over time")
METRICS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier score", "log_loss": "Log loss"}
metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
folds = bench[~bench["split"].str.startswith("test") & bench["model"].isin(models)]
st.plotly_chart(charts.fold_scores(folds, metric, METRICS[metric]))
st.caption("PR-AUC moves with the share of high-crime days, so compare models within a window and not one window with another.")

st.header("Ablation: what each feature group adds")
ab = da.load("ablation.parquet")
ab = ab[ab["horizon"] == horizon]
steps = ab[ab["kind"] == "cumulative"]
st.plotly_chart(charts.waterfall([steps["step"].iloc[0], *("+ " + steps["step"].iloc[1:]), "all features"],
                                 [steps["pr_auc"].iloc[0], *steps["pr_auc"].diff().iloc[1:], 0],
                                 ["absolute", *["relative"] * (len(steps) - 1), "total"], "Validation PR-AUC, mean of four windows"))
st.caption("LightGBM with fixed settings. The vertical axis does not start at zero. The order of the groups affects each step, "
           "so read this together with the next chart.")
drop = ab[ab["kind"] != "cumulative"].assign(name=lambda d: d["kind"].map({"leave_one_out": "without ", "candidate": "adding "}) + d["step"])
st.plotly_chart(charts.intervals(drop, "name", "Change in pooled validation PR-AUC against all features, with 95% interval"))
st.dataframe(ab.drop(columns="horizon").round(4), hide_index=True)

if horizon == da.CFG["serving_horizon"]:
    w = da.load("weather_check.json")
    known, usual, change = w["recorded"]["pr_auc"], w["seasonal_average"]["pr_auc"], w["change"]["pr_auc"]
    st.subheader("When the day's weather is not known")
    st.write(f"All scores use the recorded weather of the predicted day. With only the seasonal average, test PR-AUC of the served "
             f"model is {usual:.3f} instead of {known:.3f} (change {change['delta']:+.4f}, 95% interval {change['ci_low']:+.4f} to "
             f"{change['ci_high']:+.4f}). A real forecast should fall between the two.")

st.header("Tuning")
trials, tuning = da.load("tuning_trials.parquet"), da.load("tuning.json")
name = st.selectbox("Model", list(tuning["best_params"]), format_func=label.get)
t = trials[trials["model"] == name].dropna(axis=1, how="all")
left, right = st.columns(2)
left.plotly_chart(charts.line(t, "trial", [c for c in ("value", "best_so_far") if c in t], "Trial", "Validation PR-AUC", markers=True))
left.caption("Gaps are trials that were stopped early.")
imp = pd.DataFrame({"parameter": list(tuning["importance"][name]), "importance": list(tuning["importance"][name].values())})
if len(imp):
    right.plotly_chart(charts.bar(imp, "parameter", "importance", "", "Hyperparameter importance"))
else:
    right.info("Too few finished trials to estimate parameter importance.")
st.json(tuning["best_params"][name], expanded=False)
st.dataframe(t.round(4), hide_index=True)

st.header("Daily count forecast")
daily = da.load("daily_forecast.parquet")
daily = daily[daily["horizon"] == horizon]
c = st.columns(2)
count_models = c[0].multiselect("Count models", daily["model"].unique().tolist(), default=["lightgbm_count"], format_func=label.get)
smooth = c[1].slider("Average over days", 1, 28, 7)
st.plotly_chart(charts.actual_vs_predicted(daily, count_models, smooth))
st.dataframe(counts[counts["split"].str.startswith("test")].drop(columns="horizon").assign(model=lambda d: d["model"].map(label)).round(4), hide_index=True)
st.caption("WAPE replaces MAPE, which is undefined on days with zero crimes.")
