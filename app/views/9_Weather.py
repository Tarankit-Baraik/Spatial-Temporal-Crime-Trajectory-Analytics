import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

da.page("Weather", "Heat pushes crime up, but it rarely decides a day",
        "How much of the link between weather and crime is real, how much is the season, and what it is worth to a forecast.")
w, areas = da.load("weather_effects.json"), da.load("areas.parquet").merge(da.load("weather_areas.parquet"), on="community_area")
step, scale = w["temp_step_f"], w["area_day"]
VIEWS = {"raw": "Season ignored", "adjusted": "Same month compared"}


def frame(name: str) -> pd.DataFrame:
    d = pd.DataFrame(w[name])
    return d.assign(view=d["view"].map(VIEWS)) if "view" in d else d


slopes = frame("temperature").rename(columns={"effect_pct": "delta"})
heat = slopes[(slopes["view"] == VIEWS["adjusted"]) & (slopes["category"] == "all")].iloc[0]
c = st.columns(3)
c[0].metric(f"Citywide crime per +{step} °F", f"{heat['delta']:+.1f}%", f"95% interval {heat['ci_low']:.1f} to {heat['ci_high']:.1f}%", delta_color="off")
c[1].metric("In an average area", f"{scale['step_effect']:+.2f} crimes", f"of {scale['mean']:.1f} a day", delta_color="off")
c[2].metric("Ordinary swing in an area", f"± {scale['noise_sd']:.1f} crimes", "from one day to the next", delta_color="off")
ui.finding(f"The heat effect is real, but small next to chance. {step} °F more moves an average area by {scale['step_effect']:.2f} crimes, while its daily count "
           f"swings by about {scale['noise_sd']:.0f} anyway. That is why weather shows clearly for the whole city and barely helps to predict one area.")

st.header("The warmer the day, the more reports")
curve = pd.DataFrame(w["curve"])
long = curve.melt(["temp_from", "days"], ["all", "violent", "property", "drug", "other"], "crime", "index")
long["temperature"] = long["temp_from"].astype(int)
ui.chart(charts.line(long, "temperature", "index", f"Average temperature of the day (°F, in steps of {step})", "100 = the category's average day", color="crime", markers=True, hover_data=["days"]),
         "Crime per category by temperature of the day",
         f"On the coldest days the city reports **{100 - curve['all'].min():.0f}% less** than on an average day, in the warm steps up to **{curve['all'].max() - 100:.0f}% more**.")
st.caption("The rise stops near 70 °F: hotter days bring no further increase. Drug cases do not follow the temperature. Here 'other' includes fraud. The coldest step rests on few days.")

st.header("Is it the weather or the season?")
st.write("Summer days are warm and also long, with school out. To separate the two, the second view compares only days within the same month and year, "
         "and also removes the weekday and the 1st of the month.")
left, right = st.columns(2)
with left:
    st.subheader(f"Effect of +{step} °F")
    ui.chart(charts.intervals(slopes, "category", "Change (%), 95% interval", by="view"), f"Effect of {step} degrees more on each crime category, with and without the season")
    st.caption("Temperature keeps its effect. Within the same month, violent crime reacts most.")
with right:
    st.subheader("Effect of special conditions")
    NAMES = {"is_rain": "Rain", "is_heavy_rain": "Heavy rain (1 in or more)", "is_snow": "Snow", "is_heavy_snow": "Heavy snow (4 in or more)",
             "is_extreme_heat": "High of 90 °F or more", "is_extreme_cold": "Low of 20 °F or less"}
    cond = frame("conditions").rename(columns={"effect_pct": "delta"})
    cond["condition"] = cond["condition"].map(NAMES) + cond["days"].map("<br>{} days".format)
    ui.chart(charts.intervals(cond, "condition", "Change (%), 95% interval", by="view"), "Effect of rain, snow, heat and cold with and without the season")
    st.caption("Half or more of the apparent effect of snow, extreme heat and extreme cold is the season. Rain keeps its small effect.")

st.header("How strong the link is")
left, right = st.columns(2)
MEASURES = {"avg_temp": "Temperature", "temp_range": "Temperature range", "PRCP": "Rain", "SNOW": "Snow", "AWND": "Wind"}
corr = frame("correlation").assign(measure=lambda d: d["measure"].map(MEASURES))
with left:
    st.subheader("By weather measure")
    ui.chart(charts.bar(corr, "measure", "spearman", "", "Spearman correlation with citywide crime", color="view", barmode="group"), "Correlation of each weather measure with crime",
             "**Temperature** is the strongest lead. It drops from {:.2f} to {:.2f} once the season is taken out.".format(*corr[corr["measure"] == "Temperature"].set_index("view")["spearman"][list(VIEWS.values())]))
with right:
    st.subheader("By season and category")
    season = pd.DataFrame(w["by_season"]).pivot(index="season", columns="category", values="spearman")
    season = season.reindex(index=[s for s in ("Winter", "Spring", "Summer", "Fall") if s in season.index], columns=["all", "violent", "property", "drug", "other"])
    ui.chart(charts.heatmap(season, "", "", "Spearman", diverging=True, text=".2f"), "Correlation of temperature and crime per season and category")
st.caption("In summer the link almost disappears. It is strongest in winter, probably because a cold spell keeps people inside.")

st.header("Which areas react to heat")
above = int((areas["ci_low"] > 0).sum())
ui.finding(f"Crime rises with temperature in **{above} of {len(areas)}** areas with 95% confidence. Within a single area the plain correlation averages only "
           f"{areas['spearman'].mean():.2f}, against {corr[(corr['view'] == VIEWS['raw']) & (corr['measure'] == 'Temperature')]['spearman'].iloc[0]:.2f} for the whole city.")
ui.chart(charts.choropleth(areas, da.load("community_areas.geojson"), "effect_pct", f"Change per +{step} °F (%)"), "Map of the temperature effect per community area",
         "Heat moves **{name}** most among the areas with a clear effect ({effect_pct:+.1f}%).".format(**areas[areas["ci_low"] > 0].nlargest(1, "effect_pct").iloc[0]))
ui.table(areas[["name", "effect_pct", "ci_low", "ci_high", "spearman", "total"]].sort_values("effect_pct", ascending=False).rename(
    columns={"effect_pct": f"change per +{step} °F (%)", "ci_low": "95% low", "ci_high": "95% high", "spearman": "correlation", "total": "crimes"}).round(2), hide_index=True)
st.caption("All areas share the reading of one station at O'Hare. Small areas have wide intervals.")

st.header("The quietest days were frozen")
quiet = pd.DataFrame(w["extreme_days"]).query("kind == 'quiet'").drop(columns=["kind", "first_of_month"])
ui.finding(f"On **{(quiet['TMAX'] <= 32).sum()} of the {len(quiet)}** quietest days in five years the temperature never rose above freezing.")
ui.table(quiet, hide_index=True)

st.header("What weather is worth to the model")
ab, check = da.load("ablation.parquet"), da.load("weather_check.json")
drop = ab[(ab["horizon"] == da.CFG["serving_horizon"]) & (ab["kind"] == "leave_one_out")].set_index("step")
c = st.columns(3)
c[0].metric("PR-AUC lost without weather", f"{drop.loc['weather', 'delta']:+.4f}", "validation", delta_color="off")
c[1].metric("PR-AUC lost without the calendar", f"{drop.loc['calendar', 'delta']:+.4f}", "validation", delta_color="off")
c[2].metric("PR-AUC lost with the seasonal average only", f"{check['change']['pr_auc']['delta']:+.4f}", "test years", delta_color="off")
st.write("Recent crime and the time of year already carry most of what the temperature says. An earlier version of this project claimed the opposite. "
         "That comparison used a model without threshold-relative features and a calendar without the 1st of the month.")
ui.tape("All of this is association, not cause. Warm days also change how many people are outside, who reports, and how police work.")
ui.next_page()
