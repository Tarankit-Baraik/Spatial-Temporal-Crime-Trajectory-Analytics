import pandas as pd
import streamlit as st

import charts
import data_access as da

da.page("Error analysis", "Where the models fail on the test years, and what changes when you move the decision threshold.")
horizon = da.pick_horizon()
choice = da.load("selection.json")["horizons"][str(horizon)]
label = charts.MODEL_LABELS
model = st.selectbox("Model", list(choice["models"]), index=list(choice["models"]).index(choice["served"]), format_func=label.get)


def rows(name: str) -> pd.DataFrame:
    d = da.load(name)
    return d[(d["horizon"] == horizon) & (d["model"] == model)]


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
left, right = st.columns(2)
left.plotly_chart(charts.confusion(now, normalized))
right.plotly_chart(charts.threshold_tradeoff(grid, threshold))
c = st.columns(4)
flagged, positives, n = now["tp"] + now["fp"], now["tp"] + now["fn"], now[["tn", "fp", "fn", "tp"]].sum()
c[0].metric("Precision", f"{now['tp'] / flagged:.1%}" if flagged else "none flagged")
c[1].metric("Recall", f"{now['tp'] / positives:.1%}")
c[2].metric("False alarm rate", f"{now['fp'] / (now['fp'] + now['tn']):.1%}")
c[3].metric("Days flagged", f"{flagged / n:.1%}")
st.caption(f"The threshold chosen on validation data is {default:.3f}." if default is not None
           else "No threshold met the recall rule for this model, so it could not be selected.")

st.header("Errors by segment")
seg = rows("segments.parquet")
VALUES = {"weekday": dict(enumerate(charts.WEEKDAYS)), "month": dict(enumerate(charts.MONTHS, 1)), "community_area": da.area_names()}
c = st.columns(2)
segment = c[0].selectbox("Segment", ["community_area", "month", "weekday", "season", "volume", "year", "month_start"])
METRICS = {"error_rate": "Share of wrong calls", "fp_rate": "False alarm rate", "fn_rate": "Miss rate", "roc_auc": "ROC-AUC", "brier": "Brier score"}
metric = c[1].selectbox("Metric", list(METRICS), format_func=METRICS.get)
d = seg[seg["segment"] == segment].copy()
if segment in VALUES:
    d["value"] = d["value"].astype(int)
    d = d.sort_values("value").assign(value=lambda x: x["value"].map(VALUES[segment]))
if segment == "community_area":
    d = d.sort_values(metric, ascending=False)
    st.write(f"The 20 highest values. The table below has every area. Within one area, the average ROC-AUC is "
             f"{d['roc_auc'].mean():.2f}. The score over all areas is higher because it also rewards telling areas apart. "
             "One cutoff for all areas flags most days in some areas and almost none in others.")
st.plotly_chart(charts.bar(d.head(20), "value", metric, "", METRICS[metric]))
st.dataframe(d.drop(columns=["horizon", "model", "segment"]).round(3), hide_index=True)

mw = rows("month_weekday.parquet").pivot(index="weekday", columns="month", values="error_rate")
mw.index, mw.columns = [charts.WEEKDAYS[i] for i in mw.index], [charts.MONTHS[i - 1] for i in mw.columns]
st.subheader("Share of wrong calls by month and weekday")
st.plotly_chart(charts.heatmap(mw, "Month", "", "Error rate", text=".2f"))

st.header("Residuals of the count forecast")
hist = rows("residual_hist.parquet")
if hist.empty:
    st.info("This model predicts a class only. Pick the Poisson formula, the LightGBM count model or the GRU to see residuals.")
else:
    left, right = st.columns(2)
    left.plotly_chart(charts.residual_hist(hist, model))
    right.plotly_chart(charts.qq(rows("residual_qq.parquet"), model))
    right.caption("Randomized quantile residuals. Points on the line mean that the predicted distribution is right, not only its mean.")
    st.plotly_chart(charts.residual_scatter(rows("residual_sample.parquet")))
    st.caption("Volume groups areas by their usual daily crime level. The slanted edge at the bottom is the limit of zero crimes.")

interval = da.load("intervals.json")
st.subheader("Do the count intervals cover what they promise?")
st.write(f"Target: {interval['target']:.0%}. Average width: {interval['mean_width']:.1f} crimes. LightGBM count model, served horizon.")
st.dataframe(pd.DataFrame({"group": list(interval["coverage"]), "coverage": [f"{v:.1%}" for v in interval["coverage"].values()]}), hide_index=True)
