"""Plotly figures. No data loading. Chart styling happens here, page styling in assets/style.css."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

MODEL_LABELS = {"prevalence": "Constant rate", "poisson_window": "Poisson formula (no ML)", "logistic": "Logistic regression",
                "legacy_rf": "Original Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost",
                "lightgbm_count": "LightGBM count model", "gru": "GRU (neural network)"}
FEATURE_LABELS = {
    "crime_count": "crimes that day", "high_crime_day": "high-crime day",
    "lag_first": "newest published day", "lag_weekday": "newest same weekday", "roll_7": "7-day average", "roll_28": "28-day average", "roll_90": "90-day average",
    "std_28": "28-day spread", "ewm": "weighted recent average", "weekday_mean": "last 4 same weekdays", "trend_7_28": "7-day vs 28-day level", "trend_28_90": "28-day vs 90-day level",
    "threshold": "busy-day limit", "rel_roll_7": "7-day average vs limit", "rel_roll_28": "28-day average vs limit", "rel_roll_90": "90-day average vs limit",
    "rel_ewm": "weighted average vs limit", "rel_weekday_mean": "same weekdays vs limit", "pois_28": "28-day formula chance", "pois_90": "90-day formula chance",
    "dow": "weekday", "dow_sin": "weekday cycle (sin)", "dow_cos": "weekday cycle (cos)", "doy_sin": "season cycle (sin)", "doy_cos": "season cycle (cos)", "is_weekend": "weekend",
    "day_of_month": "day of the month", "is_month_start": "1st of the month", "is_month_end": "last day of the month", "is_holiday": "holiday", "near_holiday": "next to a holiday",
    "avg_temp": "temperature", "temp_range": "temperature range", "temp_anomaly": "warmer than usual", "PRCP": "rain", "SNOW": "snow", "AWND": "wind", "is_heavy_rain": "heavy rain",
    "is_heavy_snow": "heavy snow", "is_extreme_heat": "extreme heat", "is_extreme_cold": "extreme cold", "neighbor_roll_7": "neighbors' 7-day average", "neighbor_roll_28": "neighbors' 28-day average",
    "neighbor_trend": "neighbors' trend", "city_trend_7_90": "city, 7-day vs 90-day level", "city_trend_28_90": "city, 28-day vs 90-day level", "violent_share": "violent share",
    "property_share": "property share", "drug_share": "drug share", "area_rate": "area's share of busy days", "area_mean": "area's usual level", "area_dispersion": "area's volatility"}
GRAY = "#9a9187"
GRID, TEXT = "#35302c", "#ddd6cb"
# Validated for color blindness on the panel color, in this order.
CATEGORY = ["#db7d48", "#5e95e4", "#46b091", "#c1923b", "#d4779f", "#479a52", "#927edc", "#d7625a"]
# One fixed color per model, so filtering never repaints the others. Copper is the served model.
MODEL_COLORS = {"lightgbm_count": "#db7d48", "legacy_rf": "#5e95e4", "poisson_window": "#d4779f", "logistic": "#46b091", "catboost": "#927edc",
                "xgboost": "#479a52", "gru": "#d7625a", "lightgbm": "#c1923b", "prevalence": GRAY}
CRIME_COLORS = {"all": "#ece7df", "violent": "#db7d48", "property": "#5e95e4", "fraud": "#c1923b", "drug": "#46b091", "other": "#927edc"}
SEQUENTIAL = ["#3b2a20", "#7d4b2c", "#c77a45", "#e9b48b", "#fcefe3"]
DIVERGING = [[0, "#5e95e4"], [0.5, "#4a4541"], [1, "#e0603f"]]
# Darker versions for cells with a white number in them.
DARK_SEQUENTIAL = ["#2b211b", "#4d3323", "#74462a", "#9a5a30"]
DARK_DIVERGING = [[0, "#3f6fb5"], [0.5, "#3d3935"], [1, "#b5432c"]]
LISA_COLORS = {"high-high": "#d7625a", "low-low": "#5e95e4", "high-low": "#c1923b", "low-high": "#927edc", "not significant": "#4a4541"}
# One fixed color per feature group, in every chart.
GROUP_COLORS = dict(zip(["history", "relative", "calendar", "weather", "spatial", "mix", "encoding"], CATEGORY))
# Time-of-day and weather charts compare these two everywhere.
VIEW_COLORS = {"Season ignored": "#5e95e4", "Same month compared": "#db7d48"}
FIXED = {"group": GROUP_COLORS, "crime": CRIME_COLORS, "view": VIEW_COLORS}
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


SCALE_ABOVE = dict(title_text="", ticks="", thickness=12, len=0.6, orientation="h", y=1.01, yanchor="bottom")

# Plotly needs about 0.1 s per figure, and the same inputs give the same figure. Never change a returned figure.
cached = st.cache_resource(show_spinner=False, max_entries=50)


def feature_name(f: str) -> str:
    return FEATURE_LABELS.get(f, f)


def _layout(fig: go.Figure, x: str | None = None, y: str | None = None, height: int = 420, **kw) -> go.Figure:
    """Legend above the plot and no drag zoom, so that a phone scrolls over a chart. The toolbar still zooms."""
    named = 0 if kw.get("showlegend") is False else len({t.name for t in fig.data if t.name and t.showlegend is not False})
    top = 40 if named < 2 else 62 if named < 4 else 84      # four names take two rows on a phone, and the toolbar sits above them
    fig.update_layout(height=height, margin=dict(l=18, r=22, t=top, b=18), dragmode=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=TEXT, size=13), legend=dict(title_text="", orientation="h", x=0, y=1.02, yanchor="bottom", font_color=TEXT),
                      hoverlabel=dict(bgcolor="#dcd5c8", bordercolor="#1f1a17", font=dict(color="#1f1a17", size=14)), **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, title_font_color=TEXT, tickfont_color=TEXT, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, title_font_color=TEXT, tickfont_color=TEXT, automargin=True)
    if x is not None:
        fig.update_xaxes(title_text=x)
    if y is not None:
        fig.update_yaxes(title_text=y)
    return fig


def _reference(fig: go.Figure, **at) -> None:
    (fig.add_vline if "x" in at else fig.add_hline)(**at, line=dict(color=GRAY, dash="dash", width=1))


def _names_on_x(fig: go.Figure, x: pd.Series) -> go.Figure:
    """Without this, Plotly reads the year "2021" as a number and skips every other label."""
    return fig if pd.api.types.is_numeric_dtype(x) or pd.api.types.is_datetime64_any_dtype(x) else fig.update_xaxes(type="category")


@cached
def line(df: pd.DataFrame, x: str, y: str | list[str], xlabel: str, ylabel: str, color: str | None = None, **kw) -> go.Figure:
    fig = px.line(df, x=x, y=y, color=color, color_discrete_sequence=CATEGORY, color_discrete_map=FIXED.get(color), **kw)
    return _layout(_names_on_x(fig, df[x]), xlabel, ylabel, hovermode="x unified")


@cached
def bar(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, color: str | None = None, height: int = 420, **kw) -> go.Figure:
    fig = px.bar(df, x=x, y=y, color=color, color_discrete_sequence=CATEGORY,
                 color_discrete_map=FIXED.get(color), **kw)
    fig.update_traces(textfont_color="#1f1a17")
    return _layout(_names_on_x(fig, df[x]), xlabel, ylabel, height)


@cached
def heatmap(z: pd.DataFrame, xlabel: str, ylabel: str, value: str, diverging: bool = False, height: int = 420,
            text: str | bool = False) -> go.Figure:
    kw = dict(color_continuous_scale=DARK_DIVERGING, zmin=-1, zmax=1) if diverging else dict(color_continuous_scale=DARK_SEQUENTIAL if text else SEQUENTIAL)
    fig = px.imshow(z, aspect="auto", text_auto=text, labels=dict(x=xlabel, y=ylabel, color=value), **kw)
    fig.update_traces(textfont_color="#fff").update_coloraxes(showscale=not text, colorbar=SCALE_ABOVE)      # numbers in the cells need no scale
    return _layout(fig, height=height)


# --- distributions ---

@cached
def histogram(df: pd.DataFrame, col: str, by: str | None, label: str, log_y: bool, density: bool) -> go.Figure:
    fig = px.histogram(df, x=col, color=by, nbins=60, barmode="overlay", opacity=0.6 if by else 1, log_y=log_y,
                       histnorm="probability density" if density else None, color_discrete_sequence=CATEGORY)
    return _layout(fig, label, "Density" if density else "Rows", bargap=0.05)


@cached
def kde(df: pd.DataFrame, col: str, by: str | None, label: str, log_y: bool) -> go.Figure:
    from scipy.stats import gaussian_kde       # slow to import, and only this chart needs it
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


@cached
def box(df: pd.DataFrame, col: str, by: str | None, label: str, violin: bool, log_y: bool) -> go.Figure:
    kw = dict(x=by, y=col, color=by, color_discrete_sequence=CATEGORY, log_y=log_y)
    fig = px.violin(df, box=True, **kw) if violin else px.box(df, **kw)
    return _layout(fig, by or "", label, showlegend=False)


@cached
def pairs(df: pd.DataFrame, cols: list[str], by: str) -> go.Figure:
    fig = px.scatter_matrix(df, dimensions=cols, labels=FEATURE_LABELS, color=by, opacity=0.4, color_discrete_sequence=CATEGORY)
    fig.update_traces(diagonal_visible=False, marker_size=3)
    return _layout(fig, height=700)


@cached
def projection(df: pd.DataFrame, by: str) -> go.Figure:
    kw = dict(color_continuous_scale=SEQUENTIAL) if by == "crime_count" else dict(color_discrete_sequence=CATEGORY)
    fig = px.scatter(df, x="x", y="y", color=by, opacity=0.6, hover_data=["community_area", "crime_count"], **kw)
    return _layout(fig, "Component 1", "Component 2", height=550)


# --- maps ---

@cached
def choropleth(areas: pd.DataFrame, _geojson: dict, col: str, label: str, colors: dict | None = None,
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
    fig = px.choropleth(df, geojson=_geojson, locations="community_area", color=col, hover_name="name", labels={col: label}, **kw)
    fig.update_geos(fitbounds="locations", visible=False, projection_type="mercator", bgcolor="rgba(0,0,0,0)")
    fig.update_coloraxes(colorbar=dict(title_text="", thickness=12, len=0.6, orientation="h", y=0, yanchor="top"))
    fig.update_traces(marker_line_color="#1c1b1a", marker_line_width=1)
    return _layout(fig, height=560)


# --- models ---

def _styled(model: str) -> dict:
    return dict(name=MODEL_LABELS.get(model, model), line=dict(color=MODEL_COLORS.get(model, GRAY), width=2))


CURVES = {"roc": ("False positive rate", "True positive rate"), "pr": ("Recall", "Precision"),
          "calibration": ("Predicted probability", "Observed share of high-crime days"),
          "gains": ("Share of area-days flagged, highest risk first", "Share of high-crime days found"),
          "lift": ("Share of area-days flagged, highest risk first", "Lift over the average rate")}


@cached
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


@cached
def model_lines(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str) -> go.Figure:
    fig = go.Figure()
    for m, g in df.groupby("model"):
        fig.add_scatter(x=g[x], y=g[y], mode="lines+markers", **_styled(m))
    return _layout(fig, xlabel, ylabel, hovermode="x unified")


def _cut(values: list[float]) -> list[float]:
    """Axis range around the running total. The steps are small next to the first bar, so zero is left out."""
    running = np.cumsum(values[:-1])
    span = max(running.max() - running.min(), 1e-3)
    return [float(running.min() - 0.3 * span), float(running.max() + 0.3 * span)]


@cached
def waterfall(names: list[str], values: list[float], measure: list[str], ylabel: str) -> go.Figure:
    """Vertical build-up."""
    fig = go.Figure(go.Waterfall(
        x=names, y=values, measure=measure, textposition="outside",
        text=[f"{v:+.4f}" if k == "relative" else "" for v, k in zip(values, measure)],
        increasing_marker_color=CATEGORY[0], decreasing_marker_color=CATEGORY[1], totals_marker_color=GRAY))
    fig.update_yaxes(range=_cut(values))
    return _layout(fig, "", ylabel, height=460)


@cached
def intervals(df: pd.DataFrame, y: str, xlabel: str, by: str | None = None) -> go.Figure:
    """Dot with an interval per row, and a zero line. `by` draws two series side by side."""
    fig = go.Figure()
    for name, g in df.groupby(by, sort=False) if by else [("", df)]:
        color = FIXED[by][name] if by else CATEGORY[0]
        fig.add_scatter(x=g["delta"], y=g[y], mode="markers", name=name, showlegend=by is not None, marker=dict(size=10, color=color),
                        error_x=dict(type="data", symmetric=False, array=g["ci_high"] - g["delta"], arrayminus=g["delta"] - g["ci_low"], color=color))
    _reference(fig, x=0)
    rows = df[y].nunique()
    _layout(fig, xlabel, "", height=120 + (52 if by else 38) * rows, **(dict(scattermode="group") if by else {}))
    if by:      # long row names leave no room for a legend at the left
        fig.update_layout(legend=dict(x=1, xanchor="right")).update_yaxes(autorange="reversed")
    return fig


@cached
def change_bars(df: pd.DataFrame, y: str, x: str, xlabel: str) -> go.Figure:
    """Growth and decline around zero."""
    d = df.sort_values(x)
    fig = go.Figure(go.Bar(x=d[x], y=d[y], orientation="h", marker_color=np.where(d[x] > 0, "#e0603f", "#5e95e4"),
                           text=[f"{round(v) + 0.0:+.0f}%" for v in d[x]], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    low, high = min(d[x].min(), 0), max(d[x].max(), 0)
    room = 0.33 * (high - low)      # for the labels next to the bars
    fig.update_xaxes(range=[low - room * (low < 0), high + room * (high > 0)])
    return _layout(fig, xlabel, "", height=110 + 28 * len(d))


@cached
def center_path(df: pd.DataFrame) -> go.Figure:
    """Miles north and east of the first year, one line per category."""
    fig = go.Figure()
    for name, g in df.groupby("crime", sort=False):
        fig.add_scatter(x=g["east"], y=g["north"], mode="lines+markers+text", name=name, line=dict(color=CRIME_COLORS[name], width=4 if name == "all" else 2),
                        marker=dict(size=9 if name == "all" else 6), text=[str(y) if name == "all" and y > g["year"].min() else "" for y in g["year"]],
                        textposition="top center", customdata=g["year"], hovertemplate="%{customdata}: %{y:.2f} mi north, %{x:.2f} mi east<extra>" + name + "</extra>")
    _reference(fig, x=0)
    _reference(fig, y=0)
    fig.update_yaxes(scaleanchor="x")
    return _layout(fig, "Miles east of the 2021 position", "Miles north", height=480)


@cached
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

@cached
def confusion(c: pd.Series, normalized: bool) -> go.Figure:
    z = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], float)
    share = z / z.sum(1, keepdims=True)
    text = [[f"{s:.1%}" if normalized else f"{int(n):,}" for s, n in zip(a, b)] for a, b in zip(share, z)]
    fig = go.Figure(go.Heatmap(z=share, x=["Predicted normal", "Predicted high"], y=["Actually normal", "Actually high"],
                               zmin=0, zmax=1, colorscale=[[i / 3, v] for i, v in enumerate(DARK_SEQUENTIAL)], text=text,
                               texttemplate="%{text}", textfont=dict(size=20, color="#fff"), showscale=False,
                               hovertemplate="%{y}, %{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height=360)


@cached
def threshold_tradeoff(df: pd.DataFrame, at: float) -> go.Figure:
    flagged = df["tp"] + df["fp"]
    scores = {"Precision": (df["tp"] / flagged.where(flagged > 0)), "Recall": df["tp"] / (df["tp"] + df["fn"]),
              "F1": 2 * df["tp"] / (2 * df["tp"] + df["fp"] + df["fn"])}
    fig = go.Figure()
    for (name, y), color in zip(scores.items(), CATEGORY):
        fig.add_scatter(x=df["threshold"], y=y, mode="lines", name=name, line=dict(color=color, width=2))
    _reference(fig, x=at)
    return _layout(fig, "Probability threshold", "Score", height=360, hovermode="x unified")


@cached
def residual_hist(df: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=(df["left"] + df["right"]) / 2, y=df["count"], width=(df["right"] - df["left"]) * 0.95,
                           marker_color=MODEL_COLORS[model]))
    _reference(fig, x=0)
    return _layout(fig, "Actual minus predicted crimes", "Area-days")


@cached
def qq(df: pd.DataFrame, model: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df["theoretical"], y=df["observed"], mode="markers", name="Residuals",
                               marker=dict(color=MODEL_COLORS[model], size=6)))
    fig.add_scatter(x=[-3.2, 3.2], y=[-3.2, 3.2], mode="lines", line=dict(color=GRAY, dash="dash", width=1), name="Perfect fit")
    return _layout(fig, "Expected quantile", "Observed quantile")


@cached
def residual_scatter(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(df, x="predicted", y="residual", color="volume", opacity=0.45, color_discrete_sequence=CATEGORY,
                     category_orders={"volume": ["low", "medium", "high"]})
    _reference(fig, y=0)
    return _layout(fig, "Predicted crimes", "Actual minus predicted")


# --- explanations ---

@cached
def beeswarm(sample: pd.DataFrame, features: list[str]) -> go.Figure:
    """One dot per row and feature. Color is the rank of the feature value, blue low to red high."""
    d = sample[sample["feature"].isin(features)].copy()
    d["feature"] = d["feature"].astype(str)
    d["rank"] = d.groupby("feature")["value"].rank(pct=True)
    bins = d.groupby("feature")["shap"].transform(lambda s: pd.cut(s, 40, labels=False) if s.nunique() > 1 else 0.0)
    crowd = d.groupby([d["feature"], bins])["shap"].transform("size")
    spread = np.sqrt(crowd / crowd.groupby(d["feature"]).transform("max"))
    pos = {f: i for i, f in enumerate(reversed(features))}
    d["y"] = d["feature"].map(pos) + np.random.default_rng(0).uniform(-0.4, 0.4, len(d)) * spread
    fig = go.Figure()
    for f, g in d.groupby("feature"):      # one trace per feature, so that its name is sent once and the dots as packed numbers
        x, y, rank, value = (g[c].to_numpy("float32") for c in ("shap", "y", "rank", "value"))
        fig.add_scattergl(x=x, y=y, mode="markers", name=feature_name(f), customdata=value, showlegend=False, marker=dict(size=4, color=rank, coloraxis="coloraxis"),
                          hovertemplate="%{fullData.name} = %{customdata:.3~g}<br>SHAP %{x:.3f}<extra></extra>")
    fig.update_coloraxes(colorscale=DIVERGING, cmin=0, cmax=1, colorbar=SCALE_ABOVE | dict(tickvals=[0, 1], ticktext=["low", "high"]))
    fig.update_yaxes(tickvals=list(pos.values()), ticktext=[feature_name(f) for f in pos])
    _reference(fig, x=0)
    return _layout(fig, "SHAP value", "", height=120 + 30 * len(features))


@cached
def importance(overall: pd.DataFrame, col: str, label: str) -> go.Figure:
    d = overall.sort_values(col).assign(feature=lambda d: d["feature"].astype(str).map(feature_name))
    return bar(d, col, "feature", label, "", color="group", height=120 + 24 * len(d), orientation="h",
               category_orders={"feature": d["feature"].tolist()[::-1]})


@cached
def dependence(sample: pd.DataFrame, feature: str, color_by: str) -> go.Figure:
    d = sample[sample["feature"] == feature].set_index("row")
    other = sample[sample["feature"] == color_by].set_index("row")["value"].rename("other")
    fig = px.scatter(d.join(other), x="value", y="shap", color="other", opacity=0.6, color_continuous_scale=SEQUENTIAL,
                     labels={"other": feature_name(color_by)})
    fig.update_coloraxes(colorbar=SCALE_ABOVE | dict(title=dict(text=feature_name(color_by), side="top")))
    return _layout(fig, feature_name(feature), "SHAP value")


@cached
def contribution_waterfall(parts: pd.DataFrame, base: float, unit: str, top: int = 12) -> go.Figure:
    """`parts` has feature, value, shap. Small contributions are merged into one bar."""
    p = parts.reindex(parts["shap"].abs().sort_values(ascending=False).index)
    head, rest = p.head(top), p.iloc[top:]
    names = ["Average prediction", *(f"{feature_name(f)} = {v:.3g}" for f, v in zip(head["feature"], head["value"])),
             f"{len(rest)} other features", "This prediction"]
    values = [base, *head["shap"], rest["shap"].sum(), 0]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=names, x=values,
        measure=["absolute", *["relative"] * (len(head) + 1), "total"],
        increasing_marker_color="#e0603f", decreasing_marker_color="#5e95e4", totals_marker_color=GRAY))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=_cut(values))
    return _layout(fig, unit.capitalize(), "", height=130 + 28 * len(names))
