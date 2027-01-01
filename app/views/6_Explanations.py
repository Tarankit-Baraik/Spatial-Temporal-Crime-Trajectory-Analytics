import streamlit as st

import charts
import data_access as da
import ui

meta = da.page("Explanations", "Recent crime is the strongest clue",
               "Which inputs drive the served model, in general and for one prediction. Exact SHAP values on test rows.")
overall, sample, rows = (da.load(f"shap_{n}.parquet") for n in ("global", "sample", "rows"))
unit, names = meta["serving"]["shap_unit"], da.area_names()
ranked = overall["feature"].tolist()
groups = overall.groupby("group", as_index=False)["mean_abs_shap"].sum().sort_values("mean_abs_shap", ascending=False)
weather = groups.set_index("group").loc["weather", "mean_abs_shap"] / groups["mean_abs_shap"].sum()


def direction(feature: str) -> str:
    d = sample[sample["feature"] == feature]
    r = d["value"].corr(d["shap"], method="spearman")
    effect = f"high values {'raise' if r > 0 else 'lower'} the prediction" if abs(r) > 0.5 else "no single direction, the effect depends on the value and on the other clues"
    return f"**{charts.feature_name(feature).capitalize()}**: {effect}."


@st.fragment
def importance() -> None:
    st.header("Overall importance")
    top = st.slider("Number of features", 5, len(ranked), 15)
    left, right = st.columns(2)
    with left:
        st.subheader("Average SHAP size")
        ui.chart(charts.importance(overall.head(top), "mean_abs_shap", "Mean |SHAP|"), "Features by average SHAP size")
    with right:
        st.subheader("Loss when shuffled")
        ui.chart(charts.importance(overall.nlargest(top, "permutation_pr_auc_drop"), "permutation_pr_auc_drop", "Drop in test PR-AUC"), "Features by loss of PR-AUC when shuffled")
    st.write(f"SHAP size shows what the model uses, in units of {unit}. The loss when shuffled shows what its accuracy depends on. Related features "
             "share credit, so a small bar can still belong to an important group. The ablation on the line-up page tests whole groups.")
    if unit == "log expected count":
        st.caption("The busy-day limit ranks high when shuffled because it is used twice: as an input, and as the limit that turns a count into a chance.")
    st.subheader("Direction and spread")
    ui.chart(charts.beeswarm(sample, ranked[:top]), "SHAP values of single predictions per feature", "Start at the top row. " + direction(ranked[0]))
    st.caption("One dot is one area and day. Dots to the right raise the prediction. Red dots are high feature values, blue dots are low ones.")


@st.fragment
def one_feature() -> None:
    st.header("Effect of one feature")
    c = st.columns(2)
    feature = c[0].selectbox("Feature", ranked, format_func=charts.feature_name)
    color = c[1].selectbox("Color by", [f for f in ranked if f != feature], format_func=charts.feature_name)
    ui.chart(charts.dependence(sample, feature, color), f"SHAP value of the {charts.feature_name(feature)} against its value", direction(feature))
    st.caption("SHAP values describe this model. They are not evidence that a feature causes crime.")


@st.fragment
def one_prediction() -> None:
    st.header("One prediction")
    d = rows.sort_values("probability", ascending=False)
    pick = {"Highest risk": d, "Lowest risk": d.iloc[::-1],
            "High risk, but a normal day": d[d["actual"] == 0], "Low risk, but a high-crime day": d[d["actual"] == 1].iloc[::-1]}
    c = st.columns(2)
    kind = c[0].selectbox("Show", list(pick))
    pool = pick[kind].head(25).set_index("row")
    row = c[1].selectbox("Area and date", pool.index, format_func=lambda r: f"{names[int(pool.loc[r, 'community_area'])]}, {pool.loc[r, 'date']:%Y-%m-%d} "
                                                                           f"({pool.loc[r, 'probability']:.0%})")
    r = pool.loc[row]
    c = st.columns(3)
    c[0].metric("Calibrated probability", f"{r['probability']:.1%}")
    c[1].metric("Actual result", "High" if r["actual"] else "Normal")
    c[2].metric("Crimes that day", int(r["crime_count"]))
    parts = sample[sample["row"] == row]
    ui.chart(charts.contribution_waterfall(parts, r["base"], unit), "Contribution of each feature to this prediction", da.push_note(parts))
    st.caption(da.shap_note(unit))


ui.finding(f"The group **{groups['group'].iloc[0]}** carries {groups['mean_abs_shap'].iloc[0] / groups['mean_abs_shap'].sum():.0%} of the model's reasoning. Weather carries {weather:.0%}.")
ui.chart(charts.bar(groups, "group", "mean_abs_shap", "Feature group", "Summed mean |SHAP|"), "Summed SHAP size per feature group")
importance()
one_feature()
one_prediction()
ui.next_page()
