import streamlit as st

import charts
import data_access as da

meta = da.page("Explanations", "Which inputs drive the served model, in general and for one prediction. Exact SHAP values on test rows.")
overall, sample, rows = (da.load(f"shap_{n}.parquet") for n in ("global", "sample", "rows"))
unit, names = meta["serving"]["shap_unit"], da.area_names()
ranked = overall["feature"].tolist()

st.header("Overall importance")
top = st.slider("Number of features", 5, len(ranked), 15)
left, right = st.columns(2)
left.subheader("Average SHAP size")
left.plotly_chart(charts.importance(overall.head(top), "mean_abs_shap", f"Mean |SHAP| ({unit})"))
right.subheader("Loss when shuffled")
right.plotly_chart(charts.importance(overall.nlargest(top, "permutation_pr_auc_drop"), "permutation_pr_auc_drop", "Drop in test PR-AUC"))
st.write("The left chart shows what the model uses. The right chart shows what its accuracy depends on. Related features "
         "share credit, so a small bar can still belong to an important group. The ablation on the benchmark page tests whole groups.")
if unit == "log expected count":
    st.caption("`threshold` ranks high on the right because it is used twice: as an input, and as the limit that turns a count into a chance.")
st.subheader("Direction and spread")
st.plotly_chart(charts.beeswarm(sample, ranked[:top]))
st.caption("One dot is one area and day. Red dots are high feature values, blue dots are low ones.")
groups = overall.groupby("group", as_index=False)["mean_abs_shap"].sum().sort_values("mean_abs_shap", ascending=False)
st.plotly_chart(charts.bar(groups, "group", "mean_abs_shap", "Feature group", f"Summed mean |SHAP| ({unit})"))

st.header("Effect of one feature")
c = st.columns(2)
feature = c[0].selectbox("Feature", ranked)
color = c[1].selectbox("Color by", [f for f in ranked if f != feature])
st.plotly_chart(charts.dependence(sample, feature, color))
st.caption("SHAP values describe this model. They are not evidence that a feature causes crime.")

st.header("One prediction")
rows = rows.sort_values("probability", ascending=False)
PICK = {"Highest risk": rows, "Lowest risk": rows.iloc[::-1],
        "High risk, but a normal day": rows[rows["actual"] == 0], "Low risk, but a high-crime day": rows[rows["actual"] == 1].iloc[::-1]}
c = st.columns(2)
kind = c[0].selectbox("Show", list(PICK))
pool = PICK[kind].head(25).set_index("row")
row = c[1].selectbox("Area and date", pool.index, format_func=lambda r: f"{names[int(pool.loc[r, 'community_area'])]}, {pool.loc[r, 'date']:%Y-%m-%d} "
                                                                       f"({pool.loc[r, 'probability']:.0%})")
r = pool.loc[row]
c = st.columns(3)
c[0].metric("Calibrated probability", f"{r['probability']:.1%}")
c[1].metric("Actual result", "High" if r["actual"] else "Normal")
c[2].metric("Crimes that day", int(r["crime_count"]))
st.plotly_chart(charts.contribution_waterfall(sample[sample["row"] == row], r["base"], unit))
st.caption(da.shap_note(unit))
