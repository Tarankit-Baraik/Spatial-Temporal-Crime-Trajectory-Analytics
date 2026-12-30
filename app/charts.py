"""Plotly figures. No data loading and no Streamlit calls, so restyling happens here alone."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

MODEL_LABELS = {"prevalence": "Constant rate", "poisson_window": "Poisson formula (no ML)", "logistic": "Logistic regression",
                "legacy_rf": "Original Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost",
                "lightgbm_count": "LightGBM count model", "gru": "GRU (neural network)"}
GRAY = "#8a8a8a"
# One fixed color per model, so filtering never repaints the others.
MODEL_COLORS = {"lightgbm": "#257de0", "legacy_rf": "#f47230", "xgboost": "#00b894", "logistic": "#f2a600",
                "gru": "#ee7fac", "catboost": "#008a17", "lightgbm_count": "#6a4ce2", "poisson_window": "#ec4647",
                "prevalence": GRAY}
CATEGORY = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DIVERGING = [[0, "#1757ac"], [0.5, "#efefef"], [1, "#c23a12"]]
LISA_COLORS = {"high-high": "#ec4647", "low-low": "#257de0", "high-low": "#f2a600", "low-high": "#6a4ce2",
               "not significant": "#d5d5d5"}
# One fixed color per feature group, in every chart.
GROUP_COLORS = dict(zip(["history", "relative", "calendar", "weather", "spatial", "mix", "encoding"], CATEGORY))
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _layout(fig: go.Figure, x: str | None = None, y: str | None = None, height: int = 420, **kw) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend_title_text="", **kw)
    if x is not None:
        fig.update_xaxes(title_text=x)
    if y is not None:
        fig.update_yaxes(title_text=y)
    return fig


def _reference(fig: go.Figure, **at) -> None:
    (fig.add_vline if "x" in at else fig.add_hline)(**at, line=dict(color=GRAY, dash="dash", width=1))


def line(df: pd.DataFrame, x: str, y: str | list[str], xlabel: str, ylabel: str, color: str | None = None, **kw) -> go.Figure:
    fig = px.line(df, x=x, y=y, color=color, color_discrete_sequence=CATEGORY, **kw)
    return _layout(fig, xlabel, ylabel, hovermode="x unified")


def bar(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, color: str | None = None, height: int = 420, **kw) -> go.Figure:
    fig = px.bar(df, x=x, y=y, color=color, color_discrete_sequence=CATEGORY,
                 color_discrete_map=GROUP_COLORS if color == "group" else None, **kw)
    return _layout(fig, xlabel, ylabel, height)


def heatmap(z: pd.DataFrame, xlabel: str, ylabel: str, value: str, diverging: bool = False, height: int = 420,
            text: str | bool = False) -> go.Figure:
    kw = dict(color_continuous_scale=DIVERGING, zmin=-1, zmax=1) if diverging else dict(color_continuous_scale=SEQUENTIAL)
    fig = px.imshow(z, aspect="auto", text_auto=text, labels=dict(x=xlabel, y=ylabel, color=value), **kw)
    return _layout(fig, height=height)


# --- distributions ---

def histogram(df: pd.DataFrame, col: str, by: str | None, label: str, log_y: bool, density: bool) -> go.Figure:
    fig = px.histogram(df, x=col, color=by, nbins=60, barmode="overlay", opacity=0.6 if by else 1, log_y=log_y,
                       histnorm="probability density" if density else None, color_discrete_sequence=CATEGORY)
    return _layout(fig, label, "Density" if density else "Rows", bargap=0.05)


def kde(df: pd.DataFrame, col: str, by: str | None, label: str, log_y: bool) -> go.Figure:
    fig, grid = go.Figure(), np.linspace(df[col].min(), df[col].max(), 200)
    for i, (name, g) in enumerate(df.groupby(by) if by else [("All rows", df)]):
        v = g[col].dropna()
        if v.nunique() > 2:
            fig.add_scatter(x=grid, y=gaussian_kde(v)(grid), name=str(name), mode="lines",
                            line=dict(width=2, color=CATEGORY[i % len(CATEGORY)]))
    _layout(fig, label, "Density", showlegend=by is not None)
    # On a log axis the far tails of a KDE are numerical noise, so show four decades only.
    top = max((max(t.y) for t in fig.data), default=1)
    return fig.update_yaxes(type="log", range=[np.log10(top) - 4, np.log10(top) + 0.2]) if log_y else fig


def box(df: pd.DataFrame, col: str, by: str | None, label: str, violin: bool, log_y: bool) -> go.Figure:
    kw = dict(x=by, y=col, color=by, color_discrete_sequence=CATEGORY, log_y=log_y)
    fig = px.violin(df, box=True, **kw) if violin else px.box(df, **kw)
    return _layout(fig, by or "", label, showlegend=False)


def pairs(df: pd.DataFrame, cols: list[str], by: str) -> go.Figure:
    fig = px.scatter_matrix(df, dimensions=cols, color=by, opacity=0.4, color_discrete_sequence=CATEGORY)
    fig.update_traces(diagonal_visible=False, marker_size=3)
    return _layout(fig, height=700)


def projection(df: pd.DataFrame, by: str) -> go.Figure:
    kw = dict(color_continuous_scale=SEQUENTIAL) if by == "crime_count" else dict(color_discrete_sequence=CATEGORY)
    fig = px.scatter(df, x="x", y="y", color=by, opacity=0.6, hover_data=["community_area", "crime_count"], **kw)
    return _layout(fig, "Component 1", "Component 2", height=550)


# --- maps ---

def choropleth(areas: pd.DataFrame, geojson: dict, col: str, label: str, colors: dict | None = None,
               diverging: bool = False) -> go.Figure:
    df = areas.copy()
    if colors:
        df[col] = df[col].astype(str)
        kw = dict(color_discrete_map=colors, category_orders={col: list(colors)})
    elif diverging:
        m = float(df[col].abs().quantile(0.95))     # one extreme area must not flatten the scale
        kw = dict(color_continuous_scale=DIVERGING, range_color=(-m, m))
    else:
        kw = dict(color_continuous_scale=SEQUENTIAL)
    fig = px.choropleth(df, geojson=geojson, locations="community_area", color=col, hover_name="name", labels={col: label}, **kw)
    fig.update_geos(fitbounds="locations", visible=False, projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    fig.update_traces(marker_line_color="white", marker_line_width=0.7)
    return _layout(fig, height=650)


# --- models ---

def _styled(model: str) -> dict:
    return dict(name=MODEL_LABELS.get(model, model), line=dict(color=MODEL_COLORS.get(model, GRAY), width=2))


CURVES = {"roc": ("False positive rate", "True positive rate"), "pr": ("Recall", "Precision"),
          "calibration": ("Predicted probability", "Observed share of high-crime days"),
          "gains": ("Share of area-days flagged, highest risk first", "Share of high-crime days found"),
          "lift": ("Share of area-days flagged, highest risk first", "Lift over the average rate")}


def curve(df: pd.DataFrame, kind: str, models: list[str], positive_rate: float) -> go.Figure:
    fig, d = go.Figure(), df[(df["curve"] == kind) & df["model"].isin(models)]
    for m in models:
        g = d[d["model"] == m]
        fig.add_scatter(x=g["x"], y=g["y"], mode="lines+markers" if kind == "calibration" else "lines", **_styled(m))
    flat = {"pr": positive_rate, "lift": 1.0}.get(kind)
    end = float(d[["x", "y"]].max().max()) if kind == "calibration" and len(d) else 1.0
    fig.add_scatter(x=[0, end], y=[flat, flat] if flat else [0, end], mode="lines", line=dict(color=GRAY, dash="dash", width=1),
                    name="Perfect calibration" if kind == "calibration" else "No skill")
    return _layout(fig, *CURVES[kind], height=480)


def fold_scores(df: pd.DataFrame, metric: str, label: str) -> go.Figure:
    fig = go.Figure()
    for m, g in df.groupby("model"):
        fig.add_scatter(x=g["split"], y=g[metric], mode="lines+markers", **_styled(m))
    return _layout(fig, "Validation window", label)


def _cut(values: list[float]) -> list[float]:
    """Axis range around the running total. The steps are small next to the first bar, so zero is left out."""
    running = np.cumsum(values[:-1])
    span = max(running.max() - running.min(), 1e-3)
    return [float(running.min() - 0.3 * span), float(running.max() + 0.3 * span)]


def waterfall(names: list[str], values: list[float], measure: list[str], ylabel: str) -> go.Figure:
    """Vertical build-up."""
    fig = go.Figure(go.Waterfall(
        x=names, y=values, measure=measure, textposition="outside",
        text=[f"{v:+.4f}" if k == "relative" else "" for v, k in zip(values, measure)],
        increasing_marker_color="#257de0", decreasing_marker_color="#f47230", totals_marker_color=GRAY))
    fig.update_yaxes(range=_cut(values))
    return _layout(fig, "", ylabel, height=460)


def intervals(df: pd.DataFrame, y: str, xlabel: str) -> go.Figure:
    """Dot with confidence interval per row, zero line for reference."""
    fig = go.Figure(go.Scatter(
        x=df["delta"], y=df[y], mode="markers", marker=dict(size=9, color="#257de0"),
        error_x=dict(type="data", symmetric=False, array=df["ci_high"] - df["delta"], arrayminus=df["delta"] - df["ci_low"])))
    _reference(fig, x=0)
    return _layout(fig, xlabel, "", height=110 + 38 * len(df))


def actual_vs_predicted(df: pd.DataFrame, models: list[str], smooth: int) -> go.Figure:
    wide = {m: g.set_index("date").sort_index() for m, g in df.groupby("model") if m in models}
    fig = go.Figure()

    def mean(s):
        return s.rolling(smooth, min_periods=1).mean()
    if wide:
        actual = mean(next(iter(wide.values()))["actual"])
        fig.add_scatter(x=actual.index, y=actual, mode="lines", name="Actual", line=dict(color=GRAY, width=3))
    for m, g in wide.items():
        fig.add_scatter(x=g.index, y=mean(g["predicted"]), mode="lines", **_styled(m))
    return _layout(fig, "Date", "Crimes citywide per day", hovermode="x unified")


# --- errors ---

def confusion(c: pd.Series, normalized: bool) -> go.Figure:
    z = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], float)
    share = z / z.sum(1, keepdims=True)
    text = [[f"{s:.1%}" if normalized else f"{int(n):,}" for s, n in zip(a, b)] for a, b in zip(share, z)]
    fig = go.Figure(go.Heatmap(z=share, x=["Predicted normal", "Predicted high"], y=["Actually normal", "Actually high"],
                               zmin=0, zmax=1, colorscale=[[i / 4, v] for i, v in enumerate(SEQUENTIAL)], text=text,
                               texttemplate="%{text}", textfont_size=20, showscale=False,
                               hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=360)


def threshold_tradeoff(df: pd.DataFrame, at: float) -> go.Figure:
    flagged = df["tp"] + df["fp"]
    scores = {"Precision": (df["tp"] / flagged.where(flagged > 0)), "Recall": df["tp"] / (df["tp"] + df["fn"]),
              "F1": 2 * df["tp"] / (2 * df["tp"] + df["fp"] + df["fn"])}
    fig = go.Figure()
    for (name, y), color in zip(scores.items(), CATEGORY):
        fig.add_scatter(x=df["threshold"], y=y, mode="lines", name=name, line=dict(color=color, width=2))
    _reference(fig, x=at)
    return _layout(fig, "Probability threshold", "Score", height=360, hovermode="x unified")


def residual_hist(df: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=(df["left"] + df["right"]) / 2, y=df["count"], width=(df["right"] - df["left"]) * 0.95,
                           marker_color=MODEL_COLORS[model]))
    _reference(fig, x=0)
    return _layout(fig, "Actual minus predicted crimes", "Area-days")


def qq(df: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df["theoretical"], y=df["observed"], mode="markers", name="Residuals",
                               marker=dict(color=MODEL_COLORS[model], size=6)))
    fig.add_scatter(x=[-3.2, 3.2], y=[-3.2, 3.2], mode="lines", line=dict(color=GRAY, dash="dash", width=1), name="Perfect fit")
    return _layout(fig, "Expected quantile", "Observed quantile")


def residual_scatter(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(df, x="predicted", y="residual", color="volume", opacity=0.45, color_discrete_sequence=CATEGORY,
                     category_orders={"volume": ["low", "medium", "high"]})
    _reference(fig, y=0)
    return _layout(fig, "Predicted crimes", "Actual minus predicted")


# --- explanations ---

def beeswarm(sample: pd.DataFrame, features: list[str]) -> go.Figure:
    """One dot per row and feature. Color is the rank of the feature value, blue low to red high."""
    d = sample[sample["feature"].isin(features)].copy()
    d["feature"] = d["feature"].astype(str)
    d["rank"] = d.groupby("feature")["value"].rank(pct=True)
    bins = d.groupby("feature")["shap"].transform(lambda s: pd.cut(s, 40, labels=False) if s.nunique() > 1 else 0.0)
    crowd = d.groupby([d["feature"], bins])["shap"].transform("size")
    spread = np.sqrt(crowd / crowd.groupby(d["feature"]).transform("max"))
    pos = {f: i for i, f in enumerate(reversed(features))}
    y = d["feature"].map(pos) + np.random.default_rng(0).uniform(-0.4, 0.4, len(d)) * spread
    fig = go.Figure(go.Scattergl(
        x=d["shap"], y=y, mode="markers", customdata=d[["feature", "value"]],
        marker=dict(size=4, color=d["rank"], colorscale=DIVERGING, cmin=0, cmax=1,
                    colorbar=dict(title="Feature value", tickvals=[0, 1], ticktext=["low", "high"])),
        hovertemplate="%{customdata[0]} = %{customdata[1]:.3g}<br>SHAP %{x:.3f}<extra></extra>"))
    fig.update_yaxes(tickvals=list(pos.values()), ticktext=list(pos))
    _reference(fig, x=0)
    return _layout(fig, "SHAP value (right = higher predicted risk)", "", height=120 + 30 * len(features))


def importance(overall: pd.DataFrame, col: str, label: str) -> go.Figure:
    d = overall.sort_values(col)
    return bar(d, col, "feature", label, "", color="group", height=120 + 24 * len(d), orientation="h",
               category_orders={"feature": d["feature"].tolist()[::-1]})


def dependence(sample: pd.DataFrame, feature: str, color_by: str) -> go.Figure:
    d = sample[sample["feature"] == feature].set_index("row")
    other = sample[sample["feature"] == color_by].set_index("row")["value"].rename("other")
    fig = px.scatter(d.join(other), x="value", y="shap", color="other", opacity=0.6, color_continuous_scale=SEQUENTIAL,
                     labels={"other": color_by})
    return _layout(fig, feature, f"SHAP value of {feature}")


def contribution_waterfall(parts: pd.DataFrame, base: float, unit: str, top: int = 12) -> go.Figure:
    """`parts` has feature, value, shap. Small contributions are merged into one bar."""
    p = parts.reindex(parts["shap"].abs().sort_values(ascending=False).index)
    head, rest = p.head(top), p.iloc[top:]
    names = ["Average prediction", *(f"{f} = {v:.3g}" for f, v in zip(head["feature"], head["value"])),
             f"{len(rest)} other features", "This prediction"]
    values = [base, *head["shap"], rest["shap"].sum(), 0]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=names, x=values,
        measure=["absolute", *["relative"] * (len(head) + 1), "total"],
        increasing_marker_color="#ec4647", decreasing_marker_color="#257de0", totals_marker_color=GRAY))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=_cut(values))
    return _layout(fig, f"Model output ({unit})", "", height=130 + 28 * len(names))
