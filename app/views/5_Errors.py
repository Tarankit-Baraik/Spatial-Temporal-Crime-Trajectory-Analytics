import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

serving = da.load("meta.json")["serving"]
test = da.load("benchmark.parquet").query("split == 'test' and model == @serving['model'] and horizon == @serving['horizon']").iloc[0]
da.page("Wrong calls", f"{1 - test['precision']:.0%} of the alarms are false",
        "Where the models fail on the test years, and what changes when you move the decision threshold.")
horizon = da.pick_horizon()
choice = da.load("selection.json")["horizons"][str(horizon)]
label = charts.MODEL_LABELS
model = st.selectbox("Model", list(choice["models"]), index=list(choice["models"]).index(choice["served"]), format_func=label.get)


def rows(name: str) -> pd.DataFrame:
    d = da.load(name)
    return d[(d["horizon"] == horizon) & (d["model"] == model)]


@st.fragment
def threshold_desk() -> None:
    st.header("Decision threshold")
    grid = rows("threshold_counts.parquet")
    default = choice["models"][model]["threshold"]
    step = da.CFG["evaluation"]["threshold_step"]
    c = st.columns(3)
    year = c[0].selectbox("Period", ["all"] + sorted(set(grid["year"]) - {"all"}))
    threshold = c[1].slider("Flag a day when the probability is at least", step, 1 - step,
                            round(round((default or 0.5) / step) * step, 2), step)
    normalized = c[2].radio("Matrix shows", ["Counts", "Share of row"], horizontal=True) == "Share of row"
    grid = grid[grid["year"] == year].sort_values("threshold")
    now = grid.iloc[(grid["threshold"] - threshold).abs().argmin()]
    c = st.columns(4)
    flagged, positives, n = now["tp"] + now["fp"], now["tp"] + now["fn"], now[["tn", "fp", "fn", "tp"]].sum()
    c[0].metric("Precision", f"{now['tp'] / flagged:.1%}" if flagged else "none flagged")
    c[1].metric("Recall", f"{now['tp'] / positives:.1%}")
    c[2].metric("False alarm rate", f"{now['fp'] / (now['fp'] + now['tn']):.1%}")
    c[3].metric("Days flagged", f"{flagged / n:.1%}")
    left, right = st.columns(2)
    with left:
        ui.chart(charts.confusion(now, normalized), "Confusion matrix at the chosen threshold")
    with right:
        ui.chart(charts.threshold_tradeoff(grid, threshold), "Precision, recall and F1 for every threshold")
    if flagged:
        ui.note(f"At this cutoff, **{10 * now['fp'] / flagged:.0f} of 10** alarms are false and **{10 * now['fn'] / positives:.0f} of 10** busy days are missed. Moving it trades one mistake for the other.")
    st.caption(f"The threshold chosen on validation data is {default:.3f}." if default is not None
               else "No threshold met the recall rule for this model, so it could not be selected.")


@st.fragment
def by_segment() -> None:
    st.header("Errors by segment")
    seg = rows("segments.parquet")
    values = {"weekday": dict(enumerate(charts.WEEKDAYS)), "month": dict(enumerate(charts.MONTHS, 1)), "community_area": da.area_names()}
    c = st.columns(2)
    segment = c[0].selectbox("Segment", ["community_area", "month", "weekday", "season", "volume", "year", "month_start"],
                             format_func=lambda s: s.replace("_", " ").capitalize())
    metrics = {"error_rate": "Share of wrong calls", "fp_rate": "False alarm rate", "fn_rate": "Miss rate", "roc_auc": "ROC-AUC", "brier": "Brier score"}
    metric = c[1].selectbox("Metric", list(metrics), format_func=metrics.get)
    d = seg[seg["segment"] == segment].copy()
    if segment in values:
        d["value"] = d["value"].astype(int)
        d = d.sort_values("value").assign(value=lambda x: x["value"].map(values[segment]))
    if segment == "community_area":
        d = d.sort_values(metric, ascending=False)
        st.write(f"The 20 highest values. The table below has every area. Within one area, the average ROC-AUC is "
                 f"{d['roc_auc'].mean():.2f}. The score over all areas is higher because it also rewards telling areas apart. "
                 "One cutoff for all areas flags most days in some areas and almost none in others.")
    ui.chart(charts.bar(d.head(20), "value", metric, "", metrics[metric]), f"{metrics[metric]} by {segment.replace('_', ' ')}",
             f"Highest: **{d.loc[d[metric].idxmax(), 'value']}** ({d[metric].max():.2f}). Lowest: **{d.loc[d[metric].idxmin(), 'value']}** ({d[metric].min():.2f}).")
    ui.table(d.drop(columns=["horizon", "model", "segment"]).round(3), hide_index=True)
    mw = rows("month_weekday.parquet").pivot(index="weekday", columns="month", values="error_rate")
    mw.index, mw.columns = [charts.WEEKDAYS[i] for i in mw.index], [charts.MONTHS[i - 1] for i in mw.columns]
    st.subheader("Share of wrong calls by month and weekday")
    cells = mw.unstack().sort_values()
    ui.chart(charts.heatmap(mw, "Month", "", "Error rate", text=".2f"), "Share of wrong calls for each month and weekday",
             f"Most wrong calls: **{cells.index[-1][1]} in {cells.index[-1][0]}** ({cells.iloc[-1]:.0%}). Fewest: **{cells.index[0][1]} in {cells.index[0][0]}** ({cells.iloc[0]:.0%}).")


threshold_desk()
by_segment()

if horizon == serving["horizon"]:
    st.header("Would one cutoff per area help?")
    cut = da.load("model_checks.json")["cutoffs"]
    one, own, limit = cut["one_for_all"], cut["one_per_area"], da.CFG["insights"]["extreme_rate"]
    ui.finding(f"It is fairer, but less accurate. Areas with almost only false alarms fall from **{one['areas_mostly_false_alarm']} to {own['areas_mostly_false_alarm']}**, and areas where almost "
               f"every busy day is missed from **{one['areas_mostly_missed']} to {own['areas_mostly_missed']}**. In return F1 drops from {one['f1']:.3f} to {own['f1']:.3f}.")
    names = {"precision": "Precision", "recall_pos": "Recall", "recall_neg": "Normal days left alone", "f1": "F1", "mcc": "MCC", "flagged": "Days flagged",
             "areas_mostly_false_alarm": f"Areas with a false alarm rate above {limit:.0%}", "areas_mostly_missed": f"Areas with a miss rate above {limit:.0%}"}
    ui.table(pd.DataFrame({"measure": list(names.values()), "one cutoff for all": [one[k] for k in names], "one cutoff per area": [own[k] for k in names]}).round(3), hide_index=True)
    st.caption("Served model. Each area's cutoff was set on 2022 and 2023, so that every area is flagged equally often, then checked on the test years.")

    st.header("Does the model age?")
    age = da.load("ageing.parquet")
    age = age[age["model"].isin([serving["model"], "poisson_window", "legacy_rf"])]
    mine = age[age["model"] == serving["model"]]
    gap = mine["mean_probability"] - mine["positive_rate"]
    ui.finding(f"Its ranking does not: ROC-AUC stays between **{mine['roc_auc'].min():.2f} and {mine['roc_auc'].max():.2f}** in all {len(mine)} quarters without retraining. "
               f"Its probabilities do: they were too high in {(gap > 0).sum()} of {len(mine)} quarters, by {100 * gap.mean():.0f} points on average.")
    left, right = st.columns(2)
    with left:
        ui.chart(charts.model_lines(age, "quarter", "roc_auc", "Quarter of the test years", "ROC-AUC"), "ROC-AUC per quarter of the test years")
    with right:
        both = mine.rename(columns={"positive_rate": "Actual share of high-crime days", "mean_probability": "Average predicted probability"})
        ui.chart(charts.line(both, "quarter", ["Actual share of high-crime days", "Average predicted probability"], "Quarter of the test years", "Share", markers=True), "Predicted and actual share of high-crime days per quarter",
                 f"The widest gap is in **{mine.loc[gap.abs().idxmax(), 'quarter']}**: {mine.loc[gap.abs().idxmax(), 'mean_probability']:.0%} predicted, {mine.loc[gap.abs().idxmax(), 'positive_rate']:.0%} recorded.")
    st.caption("A live version should be recalibrated as crime levels move, even while its ranking still holds.")

st.header("Residuals of the count forecast")
hist = rows("residual_hist.parquet")
if hist.empty:
    st.info("This model predicts a class only. Pick the Poisson formula, the LightGBM count model or the GRU to see residuals.")
else:
    left, right = st.columns(2)
    with left:
        off = ((hist["left"] + hist["right"]) / 2 * hist["count"]).sum() / hist["count"].sum()
        ui.chart(charts.residual_hist(hist, model), "Histogram of actual minus predicted crimes",
                 f"On average the forecast is **{abs(off):.2f}** crimes too {'low' if off > 0 else 'high'} per area and day.")
    with right:
        ui.chart(charts.qq(rows("residual_qq.parquet"), model), "Quantile plot of the residuals")
        st.caption("Randomized quantile residuals. Points on the line mean that the predicted distribution is right, not only its mean.")
    ui.chart(charts.residual_scatter(rows("residual_sample.parquet")), "Residuals against predicted crimes")
    st.caption("Volume groups areas by their usual daily crime level. The slanted edge at the bottom is the limit of zero crimes.")

interval = da.load("intervals.json")
st.subheader("Do the count intervals cover what they promise?")
st.write(f"Target: {interval['target']:.0%}. Average width: {interval['mean_width']:.1f} crimes. LightGBM count model, served horizon.")
ui.table(pd.DataFrame({"group": [g.replace("volume_", "areas with volume: ") for g in interval["coverage"]], "coverage": [f"{v:.1%}" for v in interval["coverage"].values()]}), hide_index=True)
ui.note(f"The promise was {interval['target']:.0%}. The intervals hold between **{min(interval['coverage'].values()):.0%} and {max(interval['coverage'].values()):.0%}** of the days, so they keep it in every group."
        if min(interval["coverage"].values()) >= interval["target"] else f"The promise was {interval['target']:.0%}, but the weakest group reaches only **{min(interval['coverage'].values()):.0%}**.")
ui.next_page()
