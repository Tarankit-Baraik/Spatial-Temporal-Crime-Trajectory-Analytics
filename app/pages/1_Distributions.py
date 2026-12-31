import streamlit as st

import charts
import data_access as da

da.page("Distributions", "How the features and the daily crime counts are distributed. Based on a random sample of area-days.")
df = da.load("feature_sample.parquet")
df["high_crime_day"] = df["high_crime_day"].map({0: "normal", 1: "high"})
names = da.area_names()

c = st.columns(3)
splits = c[0].multiselect("Data split", ["train", "validation", "test"], default=["train", "validation", "test"])
seasons = c[1].multiselect("Season", sorted(df["season"].unique()), default=sorted(df["season"].unique()))
areas = c[2].multiselect("Community areas (empty = all)", sorted(names), format_func=names.get)
df = df[df["split"].isin(splits) & df["season"].isin(seasons)]
if areas:
    df = df[df["community_area"].isin(areas)]
st.caption(f"{len(df):,} sampled area-days match the filters.")
if len(df) < 20:
    st.info("Too few rows to plot. Widen the filters.")
    st.stop()

one, corr, pair, proj = st.tabs(["One feature", "Correlation", "Pair plot", "PCA and t-SNE"])
GROUPS = {"None": None, "High-crime day": "high_crime_day", "Split": "split", "Season": "season"}

with one:
    c = st.columns(4)
    col = c[0].selectbox("Feature", ["crime_count"] + da.FEATURES)
    kind = c[1].selectbox("Chart", ["Histogram", "KDE", "Box", "Violin"])
    by = GROUPS[c[2].selectbox("Split by", list(GROUPS), index=1)]
    log_y = c[3].checkbox("Log scale (y)")
    density = c[3].checkbox("Show density", disabled=kind != "Histogram")
    if kind == "Histogram":
        fig = charts.histogram(df, col, by, col, log_y, density)
    elif kind == "KDE":
        fig = charts.kde(df, col, by, col, log_y)
    else:
        fig = charts.box(df, col, by, col, kind == "Violin", log_y)
    st.plotly_chart(fig)
    if log_y and kind in ("Box", "Violin"):
        st.caption("Zero and negative values cannot appear on a log axis.")
    st.dataframe((df.groupby(by)[col] if by else df[col].to_frame()).describe().round(3))

with corr:
    st.write("Spearman rank correlation over all area-days. The filters above do not apply here.")
    matrix = da.load("correlation.parquet").pivot(index="feature_a", columns="feature_b", values="spearman")
    target = matrix["high_crime_day"].drop(["high_crime_day", "crime_count"]).sort_values(key=abs, ascending=False)
    picked = st.multiselect("Features", da.FEATURES, default=target.index[:15].tolist())
    cols = ["high_crime_day", "crime_count"] + picked
    st.plotly_chart(charts.heatmap(matrix.loc[cols, cols], "", "", "Spearman", diverging=True, height=650, text=".2f"))

with pair:
    cols = st.multiselect("Features (2 to 5)", ["crime_count"] + da.FEATURES, max_selections=5,
                          default=["crime_count", "roll_28", "rel_roll_28", "avg_temp"])
    if len(cols) >= 2:
        st.plotly_chart(charts.pairs(df.sample(min(1500, len(df)), random_state=0), cols, "high_crime_day"))
    else:
        st.info("Pick at least two features.")

with proj:
    p, pca = da.load("projection.parquet"), da.load("pca.json")
    p["high_crime_day"] = p["high_crime_day"].map({0: "normal", 1: "high"})
    c = st.columns(2)
    method = c[0].radio("Method", ["PCA", "t-SNE"], horizontal=True)
    by = c[1].selectbox("Color", ["high_crime_day", "season", "crime_count"])
    st.plotly_chart(charts.projection(p[p["method"] == method], by))
    st.write(f"The first two principal components hold {sum(pca['explained'][:2]):.0%} of the variance. "
             "Color the points by high-crime day to see how much the two classes overlap.")
    st.dataframe({k: [f"{f} ({v:+.2f})" for f, v in d.items()] for k, d in pca["loadings"].items()})
    st.caption("Distances between t-SNE clusters have no meaning. Use it to look for local groups only.")
