import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

da.page("Model line-up", "Nine suspects, and six of them tell the same story",
        "Nine models under the same rules. They were chosen on 2022 and 2023 only, then scored on 2024 and 2025.")
horizon = da.pick_horizon()
every, every_count = da.load("benchmark.parquet"), da.load("count_benchmark.parquet")
bench, counts = every[every["horizon"] == horizon], every_count[every_count["horizon"] == horizon]
choice, gate = da.load("selection.json"), da.load("gate.json")["horizons"][str(horizon)]
picked = choice["horizons"][str(horizon)]
label = charts.MODEL_LABELS
SPLITS = {"test": "Test, 2024 and 2025", "test_2024": "Test, 2024 only", "test_2025": "Test, 2025 only"}


@st.fragment
def scores() -> None:
    splits = [s for s in SPLITS if s in set(bench["split"])]
    split = st.selectbox("Period", splits + sorted(set(bench["split"]) - set(splits)), format_func=lambda s: SPLITS.get(s, f"Validation, {s}"))
    table = bench[bench["split"] == split].sort_values("pr_auc", ascending=False)
    ui.lineup([(label[m], float(v), m == picked["served"]) for m, v in zip(table["model"], table["pr_auc"])], "PR-AUC")
    top, formula = table["pr_auc"], table.set_index("model")["pr_auc"]["poisson_window"]
    ui.note(f"Only **{top.iloc[0] - top.iloc[5]:.3f}** separates the first from the sixth. The formula without machine learning is {top.iloc[0] - formula:.3f} behind the first.")
    st.caption("Height is PR-AUC, from zero. The served model is outlined in amber.")
    ui.table(table.assign(model=table["model"].map(label))[["model", "pr_auc", "roc_auc", "f1", "mcc", "precision", "recall_pos", "recall_neg", "brier", "log_loss", "ece",
                        "lift_top10", "fit_seconds", "latency_ms"]].round(4), hide_index=True)
    st.caption("Click a column to sort. Scoring is the time for all areas and one day. Higher is better, except for Brier, "
               "log loss, ECE and the two time columns. A model without an F1 had no threshold that met the recall rule.")


READING = {"roc": "The further a line bends to the top left, the better it tells busy days from normal ones. The dashed line is a coin toss.",
           "pr": "Read from left to right: the more busy days a model catches, the more false alarms come with them.",
           "calibration": "On the dashed line, a day with a 30% chance turns out busy 30% of the time. Above it the model was too careful, below it too alarmed.",
           "gains": "If you could check only some of the days, this shows how many busy days you would find by following the model.",
           "lift": "How many times more busy days there are among the flagged days than in a random pick. It falls to 1 when every day is flagged."}


@st.fragment
def curves() -> None:
    st.header("Curves")
    c = st.columns(2)
    kinds = {"roc": "ROC", "pr": "Precision and recall", "calibration": "Calibration", "gains": "Cumulative gains", "lift": "Lift"}
    kind = c[0].selectbox("Curve", list(kinds), format_func=kinds.get)
    with c[1]:
        models = da.pick_models([m for m in label if m in set(bench["model"])], horizon, label)
    d = da.load("curves.parquet")
    rate = float(bench.loc[bench["split"] == "test", "positive_rate"].iloc[0])
    ui.chart(charts.curve(d[d["horizon"] == horizon], kind, models, rate), f"{kinds[kind]} curve of the chosen models", READING[kind])
    st.header("Stability over time")
    metrics = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "brier": "Brier score", "log_loss": "Log loss"}
    metric = st.selectbox("Metric", list(metrics), format_func=metrics.get)
    folds = bench[~bench["split"].str.startswith("test") & bench["model"].isin(models)]
    wide = folds.pivot(index="split", columns="model", values=metric)
    worst = wide.idxmin() if metric in ("pr_auc", "roc_auc") else wide.idxmax()
    reading = f"**{(worst == worst.mode()[0]).sum()} of {len(worst)}** chosen models do worst in {worst.mode()[0]}. What is hard for one model is hard for the others." if len(worst) else ""
    ui.chart(charts.model_lines(folds, "split", metric, "Validation window", metrics[metric]), f"{metrics[metric]} per validation window", reading)
    st.caption("PR-AUC moves with the share of high-crime days, so compare models within a window and not one window with another.")


@st.fragment
def tuning() -> None:
    st.header("Tuning")
    trials, best = da.load("tuning_trials.parquet"), da.load("tuning.json")
    name = st.selectbox("Model", list(best["best_params"]), format_func=label.get)
    t = trials[trials["model"] == name].dropna(axis=1, how="all")
    left, right = st.columns(2)
    with left:
        ui.chart(charts.line(t.rename(columns={"value": "This trial", "best_so_far": "Best so far"}), "trial", ["This trial", "Best so far"], "Trial", "Validation PR-AUC", markers=True), "Validation score of each tuning trial",
                 f"The best score, **{t['value'].max():.3f}**, came in trial {t.loc[t['value'].idxmax(), 'trial']:.0f}, with {len(t)} trials in all. A flat end means that more would not help much.")
        st.caption("Gaps are trials that were stopped early.")
    imp = pd.DataFrame({"parameter": list(best["importance"][name]), "importance": list(best["importance"][name].values())})
    with right:
        if len(imp):
            ui.chart(charts.bar(imp, "parameter", "importance", "", "Hyperparameter importance"), "Importance of each hyperparameter",
                     f"**{imp.loc[imp['importance'].idxmax(), 'parameter']}** mattered most while tuning.")
        else:
            st.info("Too few finished trials to estimate parameter importance.")
    with st.expander("Best settings"):
        st.json(best["best_params"][name])
    with st.expander("All trials"):
        ui.table(t.round(4), hide_index=True)


@st.fragment
def count_forecast() -> None:
    st.header("Daily count forecast")
    daily = da.load("daily_forecast.parquet")
    daily = daily[daily["horizon"] == horizon]
    c = st.columns(2)
    models = c[0].multiselect("Count models", daily["model"].unique().tolist(), default=["lightgbm_count"], format_func=label.get)
    smooth = c[1].slider("Average over days", 1, 28, 7)
    mean = daily[daily["model"].isin(models)].groupby("model")[["predicted", "actual"]].mean()
    reading = f"Recorded on an average day: **{mean['actual'].iloc[0]:.0f}** crimes. Predicted: " + ", ".join(f"**{v:.0f}** by {label[m]}" for m, v in mean["predicted"].items()) + "." if len(mean) else ""
    ui.chart(charts.actual_vs_predicted(daily, models, smooth), "Actual and predicted crimes per day", reading)
    ui.table(counts[counts["split"].str.startswith("test")].drop(columns="horizon").assign(model=lambda d: d["model"].map(label)).round(4), hide_index=True)
    st.caption("WAPE replaces MAPE, which is undefined on days with zero crimes.")


st.header("Scores")
scores()
st.write(f"Selection rule: both class recalls at least {choice['rule']['min_class_recall']:.2f} in every validation window, then the "
         f"highest mean PR-AUC. Winner: **{label[picked['champion']]}**. Served model: **{label[picked['served']]}**, the best one "
         "that supports exact explanations.")
rows = [{"comparison": f"{label[v['model']]}<br>vs {label[ref]}", **d["pr_auc"]}
        for v in {gate[r]["model"]: gate[r] for r in ("champion", "served")}.values() for ref, d in v["versus"].items()]
sure = sum(r["ci_low"] > 0 for r in rows)
ui.chart(charts.intervals(pd.DataFrame(rows), "comparison", "PR-AUC gain, 95% interval"), "Gain of the chosen model over the original model and the formula",
         f"**{sure} of {len(rows)}** intervals lie fully above zero. A gain like that is hard to explain by luck.")
st.caption("Measured on the test years. Intervals resample whole weeks, because area-days in the same week are not independent.")

if horizon == da.CFG["serving_horizon"]:
    checks = da.load("model_checks.json")
    agree = pd.DataFrame(checks["agreement"])
    agree = agree.rename(index=label, columns=label)
    pairs = agree.where(~pd.DataFrame(agree.index.to_numpy()[:, None] == agree.columns.to_numpy(), agree.index, agree.columns)).stack()
    st.header("Do the models agree?")
    ui.finding(f"Yes. The six trained models rank the same days almost alike: their rank correlation is **{pairs.min():.2f} to {pairs.max():.2f}**. "
               "A different algorithm does not find new evidence. Better clues would.")
    ui.chart(charts.heatmap(agree, "", "", "Spearman", height=480, text=".2f"), "Rank correlation between the predictions of the trained models")
    avg = checks["average_of_models"]
    gain = avg["versus_served"]["pr_auc"]
    st.write(f"Averaging all six gives a test PR-AUC of {avg['pr_auc']:.3f}, {gain['delta']:+.4f} against the served model (95% interval {gain['ci_low']:+.4f} to {gain['ci_high']:+.4f}). "
             f"On validation the average also scored higher ({avg['validation_pr_auc']:.3f} against {avg['served_validation_pr_auc']:.3f}). "
             "It is not served: the gain is small, it needs six models, and it has no exact explanation.")

st.header("What does a week of delay cost?")
both = every[(every["split"] == "test")].pivot(index="model", columns="horizon", values="pr_auc").rename(index=label)
both.columns = [da.HORIZON_LABELS[h] for h in both.columns]
ui.table(both.assign(difference=both.iloc[:, -1] - both.iloc[:, 0]).sort_values(both.columns[-1], ascending=False).round(4))
st.caption("Test PR-AUC. The city publishes about a week late, so only the 8-day forecast could run in practice. The delay costs little.")
curves()

st.header("How much comes from telling areas apart?")
seg = da.load("segments.parquet").query("segment == 'community_area' and horizon == @horizon")
inside = seg.groupby("model")["roc_auc"].mean().rename("one area")
overall = bench[bench["split"] == "test"].set_index("model")["roc_auc"].rename("all areas")
within = pd.concat([overall, inside], axis=1).drop("prevalence").rename(index=label).sort_values("one area").rename_axis("model").reset_index()
ui.chart(charts.bar(within.melt("model", var_name="scored", value_name="roc_auc"), "roc_auc", "model", "ROC-AUC", "", color="scored", barmode="group", orientation="h", height=480, range_x=[0.5, 0.72]),
         "ROC-AUC over all areas and on average within one area",
         "The gap between the two bars is what a model earns by knowing the areas, not the days. For **{}** it is {:.2f}.".format(
             label[picked["served"]], overall[picked["served"]] - inside[picked["served"]]))
st.caption("The axis starts at 0.50, which is chance. Some areas have far more high-crime days than others, and the overall score rewards knowing that. Within one area the models are weaker.")

st.header("Ablation: what each feature group adds")
ab = da.load("ablation.parquet")
ab = ab[ab["horizon"] == horizon]
steps = ab[ab["kind"] == "cumulative"]
ui.chart(charts.waterfall([steps["step"].iloc[0], *("+ " + steps["step"].iloc[1:]), "all features"],
                          [steps["pr_auc"].iloc[0], *steps["pr_auc"].diff().iloc[1:], 0],
                          ["absolute", *["relative"] * (len(steps) - 1), "total"], "Validation PR-AUC, mean of four windows"), "PR-AUC gained by each feature group, added in order",
         f"After the plain history, **{steps['step'].iloc[steps['pr_auc'].diff().argmax()]}** features add the most ({steps['pr_auc'].diff().max():+.3f}).")
st.caption("LightGBM with fixed settings. The vertical axis does not start at zero. The order of the groups affects each step, "
           "so read this together with the next chart.")
drop = ab[ab["kind"] != "cumulative"].assign(name=lambda d: d["kind"].map({"leave_one_out": "without ", "candidate": "adding "}) + d["step"])
ui.chart(charts.intervals(drop, "name", "PR-AUC change, 95% interval"), "PR-AUC change when one feature group is removed or added",
         f"The model misses the **{ab[ab['kind'] == 'leave_one_out'].set_index('step')['delta'].idxmin()}** features most when they are gone. A line across zero means no clear effect.")
st.caption("Change in pooled validation PR-AUC against the model with all features.")
with st.expander("Ablation table"):
    ui.table(ab.drop(columns="horizon").round(4), hide_index=True)

if horizon == da.CFG["serving_horizon"]:
    w = da.load("weather_check.json")
    known, usual, change = w["recorded"]["pr_auc"], w["seasonal_average"]["pr_auc"], w["change"]["pr_auc"]
    st.subheader("When the day's weather is not known")
    st.write(f"All scores use the recorded weather of the predicted day. With only the seasonal average, test PR-AUC of the served "
             f"model is {usual:.3f} instead of {known:.3f} (change {change['delta']:+.4f}, 95% interval {change['ci_low']:+.4f} to "
             f"{change['ci_high']:+.4f}). A real forecast should fall between the two.")
tuning()
count_forecast()
ui.next_page()
