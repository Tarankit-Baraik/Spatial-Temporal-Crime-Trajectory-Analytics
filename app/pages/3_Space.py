import pandas as pd
import streamlit as st

import charts
import data_access as da

da.page("Space and trajectories", "Where reported crime concentrates, where it is changing, and which areas move alike.")
areas, geo, s = da.load("areas.parquet"), da.load("community_areas.geojson"), da.load("spatial.json")

VIEWS = {
    "Crimes, 2021 to 2025": ("total", {}),
    "Change from 2021 to 2025 (%)": ("change_pct", {"diverging": True}),
    "Hot spots by level (LISA)": ("lisa", {"colors": charts.LISA_COLORS}),
    "Hot spots by change (LISA)": ("lisa_change", {"colors": charts.LISA_COLORS}),
    "Trajectory cluster": ("cluster", {"colors": dict(zip(map(str, sorted(areas["cluster"].unique())), charts.CATEGORY))}),
}
view = st.selectbox("Map", list(VIEWS))
col, kw = VIEWS[view]
st.plotly_chart(charts.choropleth(areas, geo, col, view, **kw))
moran = s["global_moran"]
st.write(f"Moran's I is {moran['level']['i']:.2f} for crime levels (p = {moran['level']['p']:.3f}) and {moran['change']['i']:.2f} for "
         f"change since 2021 (p = {moran['change']['p']:.3f}). Positive values mean that neighbors resemble each other.")
st.caption("Totals are raw counts, not rates per resident, so large and busy areas stand out. LISA labels use p < 0.05 per area "
           f"without correction for testing {len(areas)} areas, so expect a few labels by chance.")

st.header("Area trajectories")
clusters = pd.DataFrame(s["clusters"]).T.rename_axis("cluster").reset_index()
best = max(s["silhouette"].values())
st.write(f"Areas are grouped by the shape of their monthly series, not by size. The best silhouette score is {best:.2f}. "
         + ("That is weak, so treat the groups as two ends of a range and not as separate types." if best < 0.25 else ""))
st.dataframe(clusters.round(1), hide_index=True)

monthly = da.load("area_monthly.parquet").merge(areas[["community_area", "name", "cluster"]], on="community_area")
mean = monthly.groupby(["cluster", "month"], as_index=False)["relative"].mean().assign(cluster=lambda d: "Cluster " + d["cluster"].astype(str))
st.plotly_chart(charts.line(mean, "month", "relative", "Month", "Crime relative to the area's own average", color="cluster"))

picked = st.multiselect("Compare areas", sorted(areas["name"]), default=areas.nlargest(3, "total")["name"].tolist(), max_selections=8)
relative = st.checkbox("Relative to each area's average", value=True)
if picked:
    st.plotly_chart(charts.line(monthly[monthly["name"].isin(picked)], "month", "relative" if relative else "crime_count", "Month",
                                "Relative level" if relative else "Crimes per day", color="name"))
st.dataframe(areas.sort_values("total", ascending=False).round(3), hide_index=True)
