import pandas as pd
import streamlit as st

import charts
import data_access as da

meta = da.page("What if", "Pick an area and a day, change the recent crime level or the weather, and see how the prediction responds.")
try:
    model = da.bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
history, weather, names = da.load("history.parquet"), da.load("weather.parquet"), da.area_names()
last = history["date"].max()
first = history["date"].min() + pd.Timedelta(days=120)      # the longest feature window is 90 days

c = st.columns(2)
area = c[0].selectbox("Community area", sorted(names, key=names.get), format_func=names.get)
date = pd.Timestamp(c[1].date_input("Day", value=last + pd.Timedelta(days=model.horizon), min_value=first,
                                    max_value=last + pd.Timedelta(days=model.horizon)))
st.caption(f"The prediction uses crime data up to {date - pd.Timedelta(days=model.horizon):%Y-%m-%d}, because the city publishes "
           f"records about a week late. The model was trained on data through {meta['serving']['trained_through']}.")
usual = da.predict.usual_weather(weather, date)

with st.form("inputs"):
    change = st.slider("Recent crime in this area (last 28 published days)", -80, 200, 0, 5, format="%d%%",
                       help="0% keeps the recorded counts.")
    st.write("Weather on the day" + (" (starts at the seasonal average)" if date > weather["date"].max() else " (starts at the recorded values)"))
    c = st.columns(5)
    LABELS = {"TMAX": "High (°F)", "TMIN": "Low (°F)", "PRCP": "Rain (in)", "SNOW": "Snow (in)", "AWND": "Wind (mph)"}
    entered = {}
    for box, (k, text) in zip(c, LABELS.items()):
        lo, hi = da.predict.WEATHER_RANGE[k]
        # The key holds the date, so a new day resets the inputs to its own weather.
        entered[k] = box.number_input(text, float(lo), float(hi), round(usual[k], 2), key=f"{k}_{date:%Y%m%d}")
    st.form_submit_button("Update prediction")

inputs = (model, history, weather, da.adjacency(), area, date)
try:
    result = da.predict.predict_row(model, da.predict.feature_row(*inputs, recent_change=change / 100, day_weather=entered))
    baseline = da.predict.predict_row(model, da.predict.feature_row(*inputs))
except ValueError as e:
    st.error(str(e))
    st.stop()

low, high = result["interval"]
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
st.plotly_chart(charts.contribution_waterfall(result["contributions"], result["base"], meta["serving"]["shap_unit"]))
st.caption("Red pushes the prediction up, blue pushes it down. The axis does not start at zero.")
st.dataframe(result["contributions"].round(4), hide_index=True)
st.caption("The model learned associations, not causes. Changing an input shows how the model reacts, not what would happen in the city.")
