import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

q = da.load("data_quality.json")
audit = q["cleaning_audit"]
gone = audit["crime"]["raw_rows"] - audit["crime"]["final_rows"]
da.page("Data quality", f"{audit['crime']['raw_rows']:,} reports came in, {gone:,} were turned away",
        "What cleaning changed, what is missing, and how the test years differ from the training years.")

st.header("Raw versus cleaned")
c = st.columns(4)
c[0].metric("Raw crime rows", f"{audit['crime']['raw_rows']:,}")
c[1].metric("Rows after cleaning", f"{audit['crime']['final_rows']:,}")
c[2].metric("Dropped: no community area", f"{audit['crime']['invalid_community_area_dropped']:,}")
c[3].metric("Area-days with zero crimes", f"{audit['zero_crime_area_days'] / audit['area_days']:.1%}")
ui.note(f"Cleaning dropped **{gone / audit['crime']['raw_rows']:.3%}** of the reports. That is too little to change the story.")
with st.expander("Full cleaning log"):
    st.json(audit)

raw, clean = (pd.DataFrame(q[k]).set_index("column") for k in ("raw_profile", "clean_profile"))
both = raw.join(clean, how="outer", lsuffix="_raw", rsuffix="_clean").reset_index()
st.subheader("Missing values and types by column")
missing = both.melt("column", ["missing_pct_raw", "missing_pct_clean"], "stage", "share")
missing["stage"], missing["share"] = missing["stage"].str.removeprefix("missing_pct_"), 100 * missing["share"]
missing = missing[missing.groupby("column")["share"].transform("max") > 0]
if len(missing):
    ui.chart(charts.bar(missing, "column", "share", "", "Missing (%)", color="stage", barmode="group"), "Missing values per column before and after cleaning",
             f"Even the emptiest column, **{missing.loc[missing['share'].idxmax(), 'column']}**, lacks only {missing['share'].max():.1f}% of its values.")
ui.table(both, hide_index=True)
st.caption("Rows without coordinates are kept: the model needs only the community area, which they have.")

st.header("Outliers")
out = pd.DataFrame(q["outliers"])
out.insert(1, "area", out["community_area"].map(da.area_names()))
total, first = out["days_above"].sum(), out["days_above_on_month_start"].sum()
ui.finding(f"**{first / max(total, 1):.0%}** of the {total:,} outlier days fall on the 1st of a month, against 3% expected by chance.")
st.write("An outlier is an area-day above its area's upper IQR fence. No row was removed, because these are real records and the days the model should find.")
ui.table(out.sort_values("days_above", ascending=False), hide_index=True)

st.header("Drift between training and test years")
rate = pd.DataFrame({"year": list(q["target_rate_by_year"]), "rate": [100 * v for v in q["target_rate_by_year"].values()]})
ui.chart(charts.bar(rate, "year", "rate", "Year", "High-crime days (%)", text_auto=".1f"), "Share of high-crime days per year",
         f"Busy days went from **{rate['rate'].iloc[0]:.0f}%** in {rate['year'].iloc[0]} to **{rate['rate'].max():.0f}%** in {rate.loc[rate['rate'].idxmax(), 'year']}. On average the test years have **{rate['rate'].tail(2).mean():.0f}%**, the years before {rate['rate'].head(3).mean():.0f}%.")
st.write("The threshold comes from 2021 and 2022, so the share of high-crime days moves as crime levels move. "
         "This is why every model is recalibrated and why 2024 and 2025 are also reported separately.")
drift = da.load("drift.parquet")
ui.chart(charts.importance(drift.nlargest(15, "psi"), "psi", "Population stability index"), "The 15 features that moved most between training and test years",
         f"Moved most: **{charts.feature_name(drift.loc[drift['psi'].idxmax(), 'feature'])}** ({drift['psi'].max():.2f}). {(drift['psi'] > 0.25).sum()} of {len(drift)} features shifted a lot, {drift['psi'].between(0.1, 0.25).sum()} moderately.")
st.caption("Rule of thumb: below 0.1 is stable, 0.1 to 0.25 is a moderate shift, above 0.25 is a large shift.")
with st.expander("Drift of every feature"):
    ui.table(drift.assign(feature=drift["feature"].astype(str).map(charts.feature_name)).round(4), hide_index=True)


@st.fragment
def per_split() -> None:
    st.header("Feature distribution per split")
    summary = da.load("split_summary.parquet")
    feature = st.selectbox("Feature", summary["feature"].unique(), format_func=charts.feature_name)
    ui.table(summary[summary["feature"] == feature].drop(columns="feature").round(3), hide_index=True)
    ui.note("Compare the mean of the training rows with the test rows. A clear jump means the model is asked about days unlike those it learned from.")


per_split()
ui.next_page()
