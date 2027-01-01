import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui

st.set_page_config(page_title=f"Chicago crime and weather | {ui.SITE}", layout="wide")
meta = da.meta()
kpis, gate, bench, serving = da.load("kpis.json"), da.load("gate.json")["horizons"], da.load("benchmark.parquet"), meta["serving"]
areas, monthly, weather = da.load("areas.parquet"), da.load("area_monthly.parquet"), da.load("weather_effects.json")
horizon = serving["horizon"]
test = bench[(bench["horizon"] == horizon) & (bench["split"] == "test")].set_index("model")
served, old, formula = (test.loc[m] for m in (serving["model"], "legacy_rf", "poisson_window"))
total = sum(y["incidents"] for y in kpis["yearly_totals"])

heat = next(r for r in weather["temperature"] if r["view"] == "adjusted" and r["category"] == "all")
with st.container(key="hero"):
    st.title("Can you see a busy day coming?", anchor=False)
    st.markdown(f"{total:,} reported crimes, {len(areas)} Chicago community areas, five years of weather. This is the case file: "
                f"what drives a busy day, how well {len(test)} models predict one, and where they get it wrong.")
    if st.button("Open the evidence", type="primary"):
        ui.go_to("Data quality")
    if st.button("Question the model"):
        ui.go_to("What if")
    ui.clues([("The suspect: warm weather", f"{heat['effect_pct']:+.1f}%", f"crime for every {weather['temp_step_f']} °F warmer, comparing days of the same month.", "Involved, not alone", False),
              ("The witness: the model", f"{served['roc_auc']:.0%}", "of the time it ranks a busy day above a normal one. A coin toss gets 50%.", "Helpful, not reliable", False)])
chosen = ui.city(ui.city_data(areas, monthly, da.load("weather.parquet"), da.load("community_areas.geojson"), "2023-07"))
if chosen:
    st.session_state["area"] = chosen
    ui.go_to("Map and areas")
st.caption("Each block is a community area. Height shows reported crimes per day in that month, color shows whether the area is above or below its own average. "
           "Drag to turn the city.")

st.header("The evidence board")
st.write("Every card opens the page behind it.")
busy = [d for d in weather["extreme_days"] if d["kind"] == "busy"]
firsts = sum(d["first_of_month"] for d in busy)
fastest = max((t for t in kpis["offence_types"][:10] if t["change_pct"] is not None), key=lambda t: t["change_pct"])
grown = areas[areas["total"] >= areas["total"].quantile(0.75)].nlargest(1, "change_pct").iloc[0]
shap = da.load("shap_global.parquet").groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False)
check = da.load("weather_check.json")["change"]["pr_auc"]
trend = [m["incidents_per_day"] for m in kpis["monthly_trend"]]
grown_series = monthly[monthly["community_area"] == grown["community_area"]].sort_values("month")["crime_count"].tolist()
opened = ui.board(
    "Will an area have an unusually busy day?",
    f"Partly predictable. The model ranks days better than chance and better than a simple formula, but {1 - served['precision']:.0%} of its alarms are false.",
    [dict(page="Crime patterns", figure=f"{firsts} of {len(busy)}", text="record days fall on the 1st of a month. Probably a recording habit.", link="See crime patterns",
          tone="photo", x=3, y=4, r=-3, sketch=["line", trend]),
     dict(page="Weather", figure=f"{heat['effect_pct']:+.1f}%", text=f"crime for every {weather['temp_step_f']} °F warmer, within the same month.", link="See the weather",
          tone="note", x=27, y=2, r=2, sketch=["bars", [c["all"] for c in weather["curve"]]]),
     dict(page="Crime patterns", figure=f"{fastest['change_pct']:+.0f}%", text=f"{fastest['primary_type'].lower()} reports from 2021 to 2025, the fastest riser among common offences.", link="See offence types",
          tone="", x=51, y=3, r=-2, sketch=None),
     dict(page="Map and areas", figure=f"{grown['change_pct']:+.0f}%", text=f"in {grown['name']}, the fastest growth among the busiest areas.", link="Open the map",
          tone="photo", x=76, y=6, r=3, sketch=["line", grown_series]),
     dict(page="Model line-up", figure=f"{old['pr_auc']:.3f} to {served['pr_auc']:.3f}", text="PR-AUC, from the original model to the new one.", link="See the line-up",
          tone="mint", x=3, y=52, r=2, sketch=["bars", sorted(test["pr_auc"])]),
     dict(page="Wrong calls", figure=f"{1 - served['precision']:.0%}", text="of flagged days turn out normal. Do not act on a single day.", link="See wrong calls",
          tone="note", x=76, y=53, r=-3, sketch=None),
     dict(page="Explanations", figure=f"{shap['history'] / shap.sum():.0%}", text="of the model's reasoning rests on an area's own recent crime.", link="See explanations",
          tone="", x=27, y=66, r=-2, sketch=["bars", shap.tolist()]),
     dict(page="What if", figure="Your turn", text=f"Pick an area and a day. Without the day's weather the model loses only {abs(check['delta']):.3f} PR-AUC.", link="Question the model",
          tone="photo", x=53, y=68, r=2, sketch=None)])
if opened:
    ui.go_to(opened)

st.header("Results on the 2024 and 2025 test years")
c = st.columns(4)
c[0].metric("Crimes, 2021 to 2025", f"{total:,}")
c[1].metric("ROC-AUC", f"{served['roc_auc']:.3f}", f"{served['roc_auc'] - old['roc_auc']:+.3f} vs original")
c[2].metric("PR-AUC", f"{served['pr_auc']:.3f}", f"{served['pr_auc'] - old['pr_auc']:+.3f} vs original")
c[3].metric("PR-AUC, no-ML formula", f"{formula['pr_auc']:.3f}")
ui.note(f"How to read the scores: a guess would reach 0.50 in ROC-AUC and **{served['positive_rate']:.2f}** in PR-AUC. Higher is better, and 1 would be a perfect witness.")
st.write(f"Served model: **{charts.MODEL_LABELS[serving['model']]}**, predicting {horizon} days ahead. "
         "The formula uses only each area's 28-day average, so it shows what machine learning adds.")

g = gate[str(horizon)]
rows = [{"Compared with": charts.MODEL_LABELS[ref], "PR-AUC difference": v["pr_auc"]["delta"], "95% CI low": v["pr_auc"]["ci_low"],
         "95% CI high": v["pr_auc"]["ci_high"]} for ref, v in g["served"]["versus"].items()]
left, right = st.columns([3, 2], vertical_alignment="center")
with left:
    ui.table(pd.DataFrame(rows).round(4), hide_index=True)
with right:
    ui.stamp("Passed" if g["served"]["passed"] else "Not passed", g["served"]["passed"])
    st.write(f"Success rule, fixed before training: PR-AUC at least {da.CFG['gates']['min_test_pr_auc_gain']} above the original model, "
             "with the whole interval above zero.")
st.write("Daily counts are noisy. If the count model's own predicted variation were exactly right, it would reach a ROC-AUC "
         f"of {g['noise_reference']['roc_auc']:.2f} (simulated). The measured score of the served model is {served['roc_auc']:.2f}.")

st.header("Limits of use")
ui.tape("""
- The data counts **reported** crime. It reflects where people report and where police patrol, not only where crime happens.
- Do not use the predictions to direct policing, housing, insurance or lending decisions about areas or people.
- "High-crime day" means busy **for that area**, compared with its own 2021 and 2022 history. It does not rank areas by danger.
- The data is a frozen snapshot. The app does not update itself.
""")
st.caption(da.source(meta))
ui.next_page()
