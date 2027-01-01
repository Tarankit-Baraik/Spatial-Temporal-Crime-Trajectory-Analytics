import numpy as np
import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

areas, geo, s, kpis = da.load("areas.parquet"), da.load("community_areas.geojson"), da.load("spatial.json"), da.load("kpis.json")
by_size = areas.sort_values("total", ascending=False)
da.page("Map and areas", "A few areas hold a third of the reports, and downtown is growing",
        "Where reported crime concentrates, where it is changing, and which areas move alike.")
monthly = da.load("area_monthly.parquet").merge(areas[["community_area", "name", "cluster"]], on="community_area")
ui.finding(f"Ten of {len(areas)} areas hold **{by_size['total'].head(10).sum() / areas['total'].sum():.0%}** of all reports. {by_size['name'].iloc[0]} comes first, then {by_size['name'].iloc[1]}.")


@st.fragment
def area_map() -> None:
    views = {
        "Crimes, 2021 to 2025": ("total", {}),
        "Change from 2021 to 2025 (%)": ("change_pct", {"diverging": True}),
        "Hot spots by level (LISA)": ("lisa", {"colors": charts.LISA_COLORS}),
        "Hot spots by change (LISA)": ("lisa_change", {"colors": charts.LISA_COLORS}),
        "Trajectory cluster": ("cluster", {"colors": dict(zip(map(str, sorted(areas["cluster"].unique())), charts.CATEGORY))}),
    }
    view = st.selectbox("Map", list(views))
    col, kw = views[view]
    hot, grew = (", ".join(areas.loc[areas[c] == "high-high", "name"].head(3)) for c in ("lisa", "lisa_change"))
    change = areas.set_index("name")["change_pct"]
    reading = {"total": f"**{by_size['name'].iloc[0]}** has {by_size['total'].iloc[0] / by_size['total'].median():.1f} times as many reports as the area in the middle of the list.",
               "change_pct": f"**{(change > 0).sum()} of {len(change)}** areas report more crime than in 2021. The strongest rise is in {change.idxmax()} ({change.max():+.0f}%), and small areas swing most.",
               "lisa": f"**{(areas['lisa'] == 'high-high').sum()}** areas are busy and have busy neighbors, such as {hot}. Crime clusters in blocks of areas, not in single ones.",
               "lisa_change": f"**{(areas['lisa_change'] == 'high-high').sum()}** areas grew together with their neighbors, such as {grew}.",
               "cluster": "Areas of one color rose and fell in the same rhythm. The chart of the trajectory groups below shows the two rhythms."}[col]
    ui.chart(charts.choropleth(areas, geo, col, view, **kw), f"Map of the community areas: {view}", reading)
    moran = s["global_moran"]
    st.write(f"Moran's I is {moran['level']['i']:.2f} for crime levels (p = {moran['level']['p']:.3f}) and {moran['change']['i']:.2f} for "
             f"change since 2021 (p = {moran['change']['p']:.3f}). Positive values mean that neighbors resemble each other.")
    st.caption("Totals are raw counts, not rates per resident, so large and busy areas stand out. LISA labels use p < 0.05 per area "
               f"without correction for testing {len(areas)} areas, so expect a few labels by chance.")


@st.fragment
def area_file() -> None:
    """Everything the project knows about one area."""
    st.header("Area file")
    names = by_size["community_area"].astype(int).tolist()
    st.session_state.setdefault("area", names[0])
    chosen = st.selectbox("Community area", names, format_func=da.area_names().get, key="area")
    a = by_size.set_index("community_area").loc[chosen]
    p = pd.DataFrame(kpis["area_profiles"]).set_index("community_area").loc[chosen]
    heat = da.load("weather_areas.parquet").set_index("community_area").loc[chosen]
    serving = da.load("meta.json")["serving"]
    seg = da.load("segments.parquet").query("segment == 'community_area' and model == @serving['model'] and horizon == @serving['horizon']")
    fit = seg.assign(value=seg["value"].astype(int)).set_index("value").loc[chosen]
    c = st.columns(4)
    c[0].metric("Reports, 2021 to 2025", f"{a['total']:,}", f"rank {names.index(chosen) + 1} of {len(names)}", delta_color="off")
    c[1].metric("Change since 2021", f"{a['change_pct']:+.0f}%", f"city {100 * (kpis['yearly_totals'][-1]['incidents'] / kpis['yearly_totals'][0]['incidents'] - 1):+.0f}%", delta_color="off")
    c[2].metric("A busy day is more than", f"{a['threshold']:g} crimes")
    c[3].metric("Most frequent offence", p["top_offence"].capitalize(), f"most often: {p['top_place'].lower()}", delta_color="off")
    c = st.columns(4)
    c[0].metric("Busiest hour", f"{p['peak_hour']:.0f}:00", "default times left out", delta_color="off")
    c[1].metric("Violent / property share", f"{p['violent_pct']:.0f}% / {p['property_pct']:.0f}%", f"arrest recorded: {p['arrest_pct']:.0f}%", delta_color="off")
    c[2].metric(f"Per +{da.CFG['insights']['temp_step_f']} °F", f"{heat['effect_pct']:+.1f}%", f"95%: {heat['ci_low']:+.1f} to {heat['ci_high']:+.1f}%", delta_color="off")
    c[3].metric("Model ROC-AUC here", f"{fit['roc_auc']:.2f}", f"false alarms {fit['fp_rate']:.0%}, missed {fit['fn_rate']:.0%}", delta_color="off")
    spot = {"high-high": "part of a hot spot", "low-low": "part of a cold spot", "high-low": "a busy area among quiet ones", "low-high": "a quiet area among busy ones"}.get(a["lisa"], "not part of a significant hot or cold spot")
    growth = s["clusters"][str(a["cluster"])]["growth_pct"]
    verdict = "no better than chance" if fit["roc_auc"] < 0.53 else "weak" if fit["roc_auc"] < 0.65 else "useful"
    ui.finding(f"**{a['name']}** is {spot}. It follows the trajectory group that changed by {growth:+.0f}% on average. The model's ranking is {verdict} here.")
    own = monthly[monthly["community_area"] == chosen][["month", "relative"]].assign(line=a["name"])
    city = monthly.groupby("month", as_index=False)["crime_count"].sum().assign(relative=lambda d: d["crime_count"] / d["crime_count"].mean(), line="Whole city")
    ui.chart(charts.line(pd.concat([own, city[["month", "relative", "line"]]]), "month", "relative", "Month", "Level against its own average", color="line"),
             f"Monthly crime in {a['name']} against the whole city",
             f"{a['name']} peaked in **{own.loc[own['relative'].idxmax(), 'month']:%B %Y}** and the city in **{city.loc[city['relative'].idxmax(), 'month']:%B %Y}**. 1.0 is the average month of each.")


@st.fragment
def compare() -> None:
    picked = st.multiselect("Compare areas", sorted(areas["name"]), default=areas.nlargest(3, "total")["name"].tolist(), max_selections=8)
    relative = st.checkbox("Relative to each area's average", value=True)
    if picked:
        ui.chart(charts.line(monthly[monthly["name"].isin(picked)], "month", "relative" if relative else "crime_count", "Month",
                             "Relative level" if relative else "Crimes per day", color="name"), "Monthly crime of the chosen areas",
                 "Lines that move together follow the seasons. A line that breaks away has a story of its own.")


@st.fragment
def ranking() -> None:
    st.header("Busiest areas per year")
    top, names = pd.DataFrame(kpis["top_areas"]), da.area_names()
    year = st.selectbox("Year", sorted(top["year"].unique(), reverse=True))
    now = top[top["year"] == year].assign(area=lambda d: d["community_area"].map(names))
    ui.table(now[["area_rank", "area", "incidents", "previous_rank"]], hide_index=True)
    stayed = (now["area_rank"] == now["previous_rank"]).sum()
    ui.note(f"**{now['area'].iloc[0]}** leads in {year} with {now['incidents'].iloc[0]:,} reports." + (f" {stayed} of the {len(now)} areas kept their rank from the year before." if now["previous_rank"].notna().any() else ""))


area_map()
area_file()

st.header("Area trajectories")
clusters = pd.DataFrame(s["clusters"]).T.rename_axis("cluster").reset_index()
best = max(s["silhouette"].values())
st.write(f"Areas are grouped by the shape of their monthly series, not by size. The best silhouette score is {best:.2f}. "
         + ("That is weak, so treat the groups as two ends of a range and not as separate types." if best < 0.25 else ""))
ui.table(clusters.round(1), hide_index=True)
mean = monthly.groupby(["cluster", "month"], as_index=False)["relative"].mean().assign(cluster=lambda d: "Cluster " + d["cluster"].astype(str))
ui.chart(charts.line(mean, "month", "relative", "Month", "Crime relative to the area's own average", color="cluster"), "Average monthly series of each trajectory group",
         f"Same seasons, different direction: crime changed by **{clusters['growth_pct'].max():+.0f}%** in one group and by **{clusters['growth_pct'].min():+.0f}%** in the other.")
compare()
left, right = st.columns(2)
movers = areas[areas["total"] >= areas["total"].median()].sort_values("change_pct")
with left:
    st.subheader("Growing and shrinking")
    ui.chart(charts.change_bars(pd.concat([movers.head(7), movers.tail(7)]).drop_duplicates("name"), "name", "change_pct", "Change from 2021 to 2025 (%)"), "Areas with the strongest growth and decline",
             f"**{movers['name'].iloc[-1]}** grew most ({movers['change_pct'].iloc[-1]:+.0f}%), **{movers['name'].iloc[0]}** is at the other end ({movers['change_pct'].iloc[0]:+.0f}%).")
    st.caption("Only the busier half of the areas, because small areas jump by chance.")
with right:
    st.subheader("The center of crime moved")
    center = pd.DataFrame(kpis["center_by_year"]).assign(crime=lambda d: d["crime_category"].str.lower())
    base = center.sort_values("year").groupby("crime")[["latitude", "longitude"]].transform("first")
    center["north"] = (center["latitude"] - base["latitude"]) * 69.0
    center["east"] = (center["longitude"] - base["longitude"]) * 69.17 * np.cos(np.radians(center["latitude"]))
    whole = center[center["crime"] == "all"].set_index("year")["north"]
    ui.chart(charts.center_path(center[center["crime"].isin(["all", "violent", "property"])]), "Path of the average crime position from 2021 to 2025")
    st.caption(f"The average position of all reports moved {whole.max():.2f} miles north by {whole.idxmax()} and then back to {whole.iloc[-1]:.2f}. "
               "A small shift for a city of 25 miles, and it fits the recovery of downtown after the pandemic.")
ranking()
with st.expander("All areas"):
    ui.table(by_size.round(3), hide_index=True)
ui.next_page()
