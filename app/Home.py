"""Overview. Start with: streamlit run app/Home.py"""
import pandas as pd
import streamlit as st

import charts
import data_access as da

meta = da.page("Overview", "Will a Chicago community area have an unusually busy day? This app shows five years of reported "
                           "crime, nine forecasting models, and how far their predictions can be trusted.")
kpis, gate = da.load("kpis.json"), da.load("gate.json")["horizons"]
bench, serving = da.load("benchmark.parquet"), meta["serving"]
horizon = serving["horizon"]
test = bench[(bench["horizon"] == horizon) & (bench["split"] == "test")].set_index("model")
served, old, formula = (test.loc[m] for m in (serving["model"], "legacy_rf", "poisson_window"))
yearly = pd.DataFrame(kpis["yearly_totals"])

st.header("Results on the 2024 and 2025 test years")
c = st.columns(4)
c[0].metric("Crimes, 2021 to 2025", f"{yearly['incidents'].sum():,}")
c[1].metric("ROC-AUC", f"{served['roc_auc']:.3f}", f"{served['roc_auc'] - old['roc_auc']:+.3f} vs original")
c[2].metric("PR-AUC", f"{served['pr_auc']:.3f}", f"{served['pr_auc'] - old['pr_auc']:+.3f} vs original")
c[3].metric("PR-AUC, no-ML formula", f"{formula['pr_auc']:.3f}")
st.write(f"Served model: **{charts.MODEL_LABELS[serving['model']]}**, predicting {horizon} days ahead. "
         "The formula uses only each area's 28-day average, so it shows what machine learning adds.")

g = gate[str(horizon)]
rows = [{"Compared with": charts.MODEL_LABELS[ref], "PR-AUC difference": v["pr_auc"]["delta"], "95% CI low": v["pr_auc"]["ci_low"],
         "95% CI high": v["pr_auc"]["ci_high"]} for ref, v in g["served"]["versus"].items()]
st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
st.write(f"Success rule, fixed before training: PR-AUC at least {da.CFG['gates']['min_test_pr_auc_gain']} above the original model, with the whole interval above zero. "
         f"Result: **{'passed' if g['served']['passed'] else 'not passed'}**. "
         "Daily counts are noisy. If the count model's own predicted variation were exactly right, it would reach a ROC-AUC "
         f"of {g['noise_reference']['roc_auc']:.2f} (simulated). The measured score of the served model is {served['roc_auc']:.2f}.")

st.header("Reported crime over time")
left, right = st.columns(2)
trend = pd.DataFrame(kpis["monthly_trend"]).assign(month=lambda d: pd.to_datetime(d["month"])).rename(
    columns={"incidents_per_day": "Monthly average", "trailing_12m": "Trailing 12 months"})
left.plotly_chart(charts.line(trend, "month", ["Monthly average", "Trailing 12 months"], "Month", "Crimes per day"))
mix = pd.DataFrame(kpis["category_by_year"]).assign(year=lambda d: d["year"].astype(str))
right.plotly_chart(charts.bar(mix, "year", "share_pct", "Year", "Share of crimes (%)", color="crime_category"))

left, right = st.columns(2)
left.subheader("Hour and weekday")
hours = pd.DataFrame(kpis["hour_by_weekday"]).pivot(index="weekday", columns="hour", values="incidents_per_day")
hours.index = [charts.WEEKDAYS[i] for i in hours.index]
left.plotly_chart(charts.heatmap(hours, "Hour", "", "Crimes per day"))
left.caption("The jump at hour 0 is probably a recording habit: an unknown time entered as midnight. The data cannot confirm it.")
right.subheader("The 1st of the month is different")
start = pd.DataFrame(kpis["month_start_effect"])
right.plotly_chart(charts.bar(start, "crime_category", "uplift_pct", "", "Difference from other days (%)"))
right.caption("Probably also a recording habit, since fraud rises most: an unknown date entered as the 1st. "
              "The model uses the pattern, but do not read it as more crime on that day.")

st.header("Yearly totals and busiest areas")
left, right = st.columns(2)
left.dataframe(yearly.rename(columns={"incidents": "crimes", "yoy_pct": "change vs year before (%)"}).round(3), hide_index=True)
top, names = pd.DataFrame(kpis["top_areas"]), da.area_names()
year = right.selectbox("Year", sorted(top["year"].unique(), reverse=True))
right.dataframe(top[top["year"] == year].assign(area=lambda d: d["community_area"].map(names))[["area_rank", "area", "incidents", "previous_rank"]], hide_index=True)

st.header("Limits of use")
st.markdown("""
- The data counts **reported** crime. It reflects where people report and where police patrol, not only where crime happens.
- Do not use the predictions to direct policing, housing, insurance or lending decisions about areas or people.
- "High-crime day" means busy **for that area**, compared with its own 2021 and 2022 history. It does not rank areas by danger.
- The data is a frozen snapshot. The app does not update itself.
""")
