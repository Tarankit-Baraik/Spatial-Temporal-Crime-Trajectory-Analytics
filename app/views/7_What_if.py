import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

meta = da.page("What if", "Pick a day and question the model",
               "Choose an area and a day, change the recent crime level or the weather, and see how the prediction responds.")
try:
    model = da.bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
from src.models import predict  # noqa: E402  (after the bundle, so the page header shows while the libraries load)

history, weather, names = da.load("history.parquet"), da.load("weather.parquet"), da.area_names()
last = history["date"].max()
first = history["date"].min() + pd.Timedelta(days=120)      # the longest feature window is 90 days

c = st.columns(2)
area = c[0].selectbox("Community area", sorted(names, key=names.get), format_func=names.get)
date = pd.Timestamp(c[1].date_input("Day", value=last + pd.Timedelta(days=model.horizon), min_value=first,
                                    max_value=last + pd.Timedelta(days=model.horizon)))
st.caption(f"The prediction uses crime data up to {date - pd.Timedelta(days=model.horizon):%Y-%m-%d}, because the city publishes "
           f"records about a week late. The model was trained on data through {meta['serving']['trained_through']}.")
usual = predict.usual_weather(weather, date)

with st.form("inputs"):
    change = st.slider("Recent crime in this area (last 28 published days)", -80, 200, 0, 5, format="%d%%",
                       help="0% keeps the recorded counts.")
    st.write("Weather on the day" + (" (starts at the seasonal average)" if date > weather["date"].max() else " (starts at the recorded values)"))
    c = st.columns(5)
    LABELS = {"TMAX": "High (°F)", "TMIN": "Low (°F)", "PRCP": "Rain (in)", "SNOW": "Snow (in)", "AWND": "Wind (mph)"}
    entered = {}
    for box, (k, text) in zip(c, LABELS.items()):
        lo, hi = predict.WEATHER_RANGE[k]
        # The key holds the date, so a new day resets the inputs to its own weather.
        entered[k] = box.number_input(text, float(lo), float(hi), round(usual[k], 2), key=f"{k}_{date:%Y%m%d}")
    st.form_submit_button("Update prediction", type="primary")


@st.cache_data(show_spinner=False, max_entries=500)
def answer(area: int, date: pd.Timestamp, change: float = 0.0, day_weather: dict | None = None) -> dict:
    return predict.predict_row(model, predict.feature_row(model, history, weather, da.adjacency(), area, date, change, day_weather))


try:
    result, baseline = answer(area, date, change / 100, entered), answer(area, date)
except ValueError as e:
    st.error(str(e))
    st.stop()

low, high = result["interval"]
st.header("The model's answer")
ui.stamp("Flagged" if result["high_crime"] else "Not flagged", not result["high_crime"])
ui.meter(result["probability"], result["operating_threshold"], f"Chance of a high-crime day {result['probability']:.1%}, flagged from {result['operating_threshold']:.1%}")
c = st.columns(4)
c[0].metric("Chance of a high-crime day", f"{result['probability']:.1%}",
            f"{100 * (result['probability'] - baseline['probability']):+.1f} points vs unchanged inputs", delta_color="off")
c[1].metric("Expected crimes", f"{result['expected_count']:.1f}")
c[2].metric(f"{result['coverage']:.0%} interval", f"{low:.0f} to {high:.0f}")
c[3].metric("High means more than", f"{result['area_threshold']:g} crimes")
st.write(f"The model {'**flags**' if result['high_crime'] else 'does **not** flag'} this day: its threshold is "
         f"{result['operating_threshold']:.1%}, set on validation data.")
actual = history[(history["community_area"] == area) & (history["date"] == date)]
if len(actual):
    st.write(f"Recorded that day: **{int(actual['crime_count'].iloc[0])}** crimes.")

st.subheader("What drives this prediction")
ui.chart(charts.contribution_waterfall(result["contributions"], result["base"], meta["serving"]["shap_unit"]), "Contribution of each input to this prediction", da.push_note(result["contributions"]))
st.caption(da.shap_note(meta["serving"]["shap_unit"]))
with st.expander("All contributions"):
    ui.table(result["contributions"].assign(feature=lambda d: d["feature"].map(charts.feature_name)).round(4), hide_index=True)
ui.tape("The model learned associations, not causes. Changing an input shows how the model reacts, not what would happen in the city.")
ui.next_page()
