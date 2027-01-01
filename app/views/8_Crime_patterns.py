import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

kpis, weather = da.load("kpis.json"), da.load("weather_effects.json")
yearly = pd.DataFrame(kpis["yearly_totals"])
peak, latest = yearly.loc[yearly["incidents"].idxmax()], yearly.iloc[-1]
da.page("Crime patterns", f"Reported crime peaked in {peak['year']:.0f}, and the record days share a date",
        "What is reported, where, and when. The patterns here are the clues that the models later use.")


def frame(name: str) -> pd.DataFrame:
    d = pd.DataFrame(kpis[name])
    return d.assign(crime=d["crime_category"].str.lower()) if "crime_category" in d else d


def sentence(s: pd.Series) -> pd.Series:
    return s.str.capitalize()


st.header("Reported crime over time")
ui.finding(f"**{peak['incidents']:,.0f}** crimes were reported in {peak['year']:.0f}, the highest of the five years, and {latest['incidents']:,.0f} in {latest['year']:.0f}.")
left, right = st.columns(2)
trend = frame("monthly_trend").assign(month=lambda d: pd.to_datetime(d["month"])).rename(
    columns={"incidents_per_day": "Monthly average", "trailing_12m": "Trailing 12 months"})
with left:
    ui.chart(charts.line(trend, "month", ["Monthly average", "Trailing 12 months"], "Month", "Crimes per day"), "Reported crimes per day by month, 2021 to 2025",
             f"Summers rise and winters fall. The busiest twelve months in a row ended in **{trend.loc[trend['Trailing 12 months'].idxmax(), 'month']:%B %Y}**.")
mix = frame("category_by_year").assign(year=lambda d: d["year"].astype(str))
shares = mix.pivot(index="crime", columns="year", values="share_pct")
shift = (shares.iloc[:, -1] - shares.iloc[:, 0]).sort_values(key=abs)
with right:
    ui.chart(charts.bar(mix, "year", "share_pct", "Year", "Share of crimes (%)", color="crime"), "Share of each crime category per year",
             f"**{shift.index[-1].capitalize()}** crime changed its share most: {shift.iloc[-1]:+.1f} points from {shares.columns[0]} to {shares.columns[-1]}.")
ui.table(yearly.assign(arrest_rate=100 * yearly["arrest_rate"], domestic_rate=100 * yearly["domestic_rate"]).rename(
    columns={"incidents": "crimes", "yoy_pct": "change vs year before (%)", "arrest_rate": "with arrest (%)", "domestic_rate": "domestic (%)"}).round(1), hide_index=True)

st.header("Which offences rose and which fell")
offences = frame("offence_types").assign(offence=lambda d: sentence(d["primary_type"]))
moving = offences.dropna(subset=["change_pct"]).sort_values("change_pct")
up, down = moving.iloc[-1], moving.iloc[0]
ui.finding(f"**{up['offence']}** reports changed most upward ({up['change_pct']:+.0f}%) and **{down['offence'].lower()}** reports most downward "
           f"({down['change_pct']:+.0f}%) between 2021 and 2025. 2021 was still a pandemic year.")
left, right = st.columns(2)
with left:
    ui.chart(charts.bar(offences.sort_values("incidents"), "incidents", "offence", "Reports, 2021 to 2025", "", color="crime", height=530, orientation="h",
                        category_orders={"offence": offences["offence"].tolist()}), "Number of reports per offence type",
             f"**{offences['offence'].iloc[0]}** and **{offences['offence'].iloc[1].lower()}** alone make up {offences['share_pct'].head(2).sum():.0f}% of all reports.")
with right:
    ui.chart(charts.change_bars(moving, "offence", "change_pct", "Change from 2021 to 2025 (%)"), "Change in reports per offence type from 2021 to 2025",
             f"**{(moving['change_pct'] > 0).sum()} of {len(moving)}** common offences are reported more often than in 2021.")

st.header("Most reports do not lead to an arrest")
outcome = frame("outcome_by_year").assign(year=lambda d: d["year"].astype(str))
arrests = yearly["arrest_rate"] * 100
ui.finding(f"An arrest is recorded for **{arrests.iloc[-1]:.1f}%** of the reports of {latest['year']:.0f}, against {arrests.iloc[0]:.1f}% in {yearly['year'].iloc[0]}. "
           "Drug cases are the exception, because police usually open them with an arrest.")
pick = st.segmented_control("Show the share of reports", ["with an arrest", "marked domestic"], default="with an arrest", required=True)
column = "arrest_pct" if pick == "with an arrest" else "domestic_pct"
last = outcome[outcome["year"] == outcome["year"].max()].sort_values(column)
ui.chart(charts.line(outcome, "year", column, "Year", f"Reports {pick} (%)", color="crime", markers=True), f"Share of reports {pick} per category and year",
         f"In {last['year'].iloc[0]}, **{last['crime'].iloc[-1]}** reports have the highest share ({last[column].iloc[-1]:.0f}%) and **{last['crime'].iloc[0]}** reports the lowest ({last[column].iloc[0]:.1f}%).")
st.caption("As recorded in the frozen snapshot. Arrests can be added to a case later, so recent years may still rise. The models do not use arrests for that reason.")

st.header("Where it happens")
places = frame("locations").assign(place=lambda d: sentence(d["place"]), top_offence=lambda d: d["top_offence"].str.lower())
ui.finding(f"The **{places['place'].iloc[0].lower()}** and homes come first: the top three kinds of place hold {places['share_pct'].head(3).sum():.0f}% of all reports.")
ui.chart(charts.bar(places.sort_values("share_pct"), "share_pct", "place", "Share of reports (%)", "", height=520, orientation="h", hover_data=["top_offence", "incidents"],
                    category_orders={"place": places["place"].tolist()}), "Share of reports per kind of place")
ui.table(places.rename(columns={"share_pct": "share (%)", "top_offence": "most frequent offence", "incidents": "crimes"}).round(1), hide_index=True)

st.header("When it happens")
left, right = st.columns(2)
hours = frame("hour_by_weekday").pivot(index="weekday", columns="hour", values="incidents_per_day")
hours.index = [charts.WEEKDAYS[i] for i in hours.index]
with left:
    st.subheader("Hour and weekday")
    day, hour = hours.drop(columns=[0, 12]).stack().idxmax()
    ui.chart(charts.heatmap(hours, "Hour", "", "Crimes per day"), "Crimes per hour for each weekday", f"Apart from midnight and noon, **{day} at {hour}:00** is the busiest hour of the week.")
    st.caption("The jump at hour 0 is probably a recording habit: an unknown time entered as midnight. Noon stands out for the same reason. The data cannot confirm it.")
with right:
    st.subheader("Hour by category")
    ui.chart(charts.line(frame("hour_by_category"), "hour", "share_pct", "Hour", "Share of the category's reports (%)", color="crime"), "Spread of each category over the hours of the day")
    st.caption("Fraud follows office hours and default times. Violent crime stays high until after midnight.")
st.subheader("Month by category")
season = frame("month_by_category").assign(month=lambda d: d["month"].map(lambda m: charts.MONTHS[m - 1]))
ui.chart(charts.line(season, "month", "seasonal_index", "Month", "100 = the category's average month", color="crime", markers=True), "Seasonal index per category and month")
st.caption("Violent crime peaks from May to September and property crime from June to October. Drug cases go the other way: they depend on police activity.")

st.header("The 1st of the month is different")
days = pd.DataFrame(weather["extreme_days"])
busy, quiet = (days[days["kind"] == k].drop(columns="kind") for k in ("busy", "quiet"))
ui.finding(f"**{busy['first_of_month'].sum()} of the {len(busy)}** busiest days in five years fall on the 1st of a month. By chance it would be fewer than one.")
start = frame("month_start_effect")
ui.chart(charts.bar(start, "crime", "uplift_pct", "", "Difference from other days (%)"), "How much busier the 1st of the month is, by category",
         f"**{start.loc[start['uplift_pct'].idxmax(), 'crime'].capitalize()}** reports jump by {start['uplift_pct'].max():.0f}% on the 1st, **{start.loc[start['uplift_pct'].idxmin(), 'crime']}** reports change by only {start['uplift_pct'].min():.0f}%.")
st.caption("Probably a recording habit, since fraud rises most: an unknown date entered as the 1st. "
           "The model uses the pattern, but do not read it as more crime on that day.")
left, right = st.columns(2)
with left:
    st.subheader("Busiest days")
    ui.table(busy, hide_index=True)
with right:
    st.subheader("Quietest days")
    ui.table(quiet, hide_index=True)

st.header("Holidays")
off = pd.DataFrame(weather["holidays"]).rename(columns={"mean": "delta", "min": "ci_low", "max": "ci_high"}).sort_values("delta")
low, high = off.iloc[0], off.iloc[-1]
ui.finding(f"**{low['holiday']}** is the calmest holiday ({low['delta']:+.0f}%) and **{high['holiday']}** the busiest ({high['delta']:+.0f}%), "
           "compared with what the month, the weekday and the 1st of the month would suggest.")
ui.chart(charts.intervals(off, "holiday", "Difference from an ordinary day (%)"), "Effect of each federal holiday on reported crime")
st.caption("The dot is the average, the line runs from the lowest to the highest year. Five years give at most five days per holiday, so read the line and not only the dot.")
ui.next_page()
