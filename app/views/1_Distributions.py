import streamlit as st

import charts
import data_access as da
import ui

da.page("Distributions", "Busy days look a lot like ordinary days",
        "How the features and the daily crime counts are distributed. No single clue separates the two groups, which is why the case is hard. "
        "Based on a random sample of area-days.")
df = da.load("feature_sample.parquet")
df["high_crime_day"] = df["high_crime_day"].map({0: "normal", 1: "high"})
names = da.area_names()
target = da.load("correlation.parquet").query("feature_a == 'high_crime_day'").set_index("feature_b")["spearman"].drop(["high_crime_day", "crime_count"])
best = target.abs().idxmax()
ui.finding(f"The single feature most related to a high-crime day is the **{charts.feature_name(best)}**, with a rank correlation of only **{target[best]:.2f}**.")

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

GROUPS = {"None": None, "High-crime day": "high_crime_day", "Split": "split", "Season": "season"}


@st.fragment
def one_feature() -> None:
    c = st.columns(4)
    col = c[0].selectbox("Feature", ["crime_count"] + da.FEATURES, format_func=charts.feature_name)
    kind = c[1].selectbox("Chart", ["Histogram", "KDE", "Box", "Violin"])
    by = GROUPS[c[2].selectbox("Split by", list(GROUPS), index=1)]
    log_y = c[3].checkbox("Log scale (y)")
    density = c[3].checkbox("Show density", disabled=kind != "Histogram")
    name = charts.feature_name(col)
    if kind == "Histogram":
        fig = charts.histogram(df, col, by, name, log_y, density)
    elif kind == "KDE":
        fig = charts.kde(df, col, by, name, log_y)
    else:
        fig = charts.box(df, col, by, name, kind == "Violin", log_y)
    if by:
        middle = df.groupby(by)[col].median()
        reading = f"Middle value of **{name}**: " + ", ".join(f"**{v:.3g}** for {g}" for g, v in middle.items()) + ". The closer these are, the less the clue tells on its own."
    else:
        low, high = df[col].quantile([0.25, 0.75])
        reading = f"Half of the sampled days lie between **{low:.3g} and {high:.3g}**."
    ui.chart(fig, f"{kind} of {name}", reading)
    if log_y and kind in ("Box", "Violin"):
        st.caption("Zero and negative values cannot appear on a log axis.")
    ui.table((df.groupby(by)[col] if by else df[col].to_frame()).describe().round(3))


@st.fragment
def correlation() -> None:
    st.write("Spearman rank correlation over all area-days. The filters above do not apply here.")
    matrix = da.load("correlation.parquet").pivot(index="feature_a", columns="feature_b", values="spearman")
    picked = st.multiselect("Features", da.FEATURES, format_func=charts.feature_name, default=target.sort_values(key=abs, ascending=False).index[:12].tolist())
    cols = ["high_crime_day", "crime_count"] + picked
    m = matrix.loc[cols, cols].rename(index=charts.feature_name, columns=charts.feature_name)
    (a, b), r = next(((p, v) for p, v in m.stack().sort_values(key=abs, ascending=False).items() if p[0] != p[1]))
    ui.chart(charts.heatmap(m, "", "", "Spearman", diverging=True, height=650, text=".2f"), "Rank correlation between the chosen features",
             f"The closest pair is **{a}** and **{b}** ({r:.2f}). Two clues that say the same thing count as one.")


@st.fragment
def pair_plot() -> None:
    cols = st.multiselect("Features (2 to 5)", ["crime_count"] + da.FEATURES, max_selections=5, format_func=charts.feature_name,
                          default=["crime_count", "roll_28", "rel_roll_28", "avg_temp"])
    if len(cols) >= 2:
        ui.chart(charts.pairs(df.sample(min(1500, len(df)), random_state=0), cols, "high_crime_day"), "Scatter plots of every pair of the chosen features",
                 "Look for a panel where the two colors split apart. A clean split would solve the case; overlap leaves doubt.")
    else:
        st.info("Pick at least two features.")


@st.fragment
def projections() -> None:
    p, pca = da.load("projection.parquet"), da.load("pca.json")
    p["high_crime_day"] = p["high_crime_day"].map({0: "normal", 1: "high"})
    c = st.columns(2)
    method = c[0].radio("Method", ["PCA", "t-SNE"], horizontal=True)
    by = c[1].selectbox("Color", ["high_crime_day", "season", "crime_count"], format_func=charts.feature_name)
    ui.chart(charts.projection(p[p["method"] == method], by), f"{method} projection of sampled area-days")
    st.write(f"The first two principal components hold {sum(pca['explained'][:2]):.0%} of the variance. "
             "Color the points by high-crime day to see how much the two classes overlap.")
    ui.table({k: [f"{charts.feature_name(f)} ({v:+.2f})" for f, v in d.items()] for k, d in pca["loadings"].items()})
    st.caption("Distances between t-SNE clusters have no meaning. Use it to look for local groups only.")


VIEWS = {"One feature": one_feature, "Correlation": correlation, "Pair plot": pair_plot, "PCA and t-SNE": projections}
for tab, draw in zip(st.tabs(list(VIEWS), on_change="rerun", key="view"), VIEWS.values()):
    if tab.open:
        with tab:
            draw()
ui.next_page()
