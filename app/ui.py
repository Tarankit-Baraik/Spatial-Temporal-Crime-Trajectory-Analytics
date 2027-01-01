"""Look and layout shared by all pages: page title, notes, notices, stamps and the two custom components.
Paper = a finding, a red notice = a limit, a stamp = a verdict. Styling is in app/assets/."""
import html
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).parent / "assets"
SITE = "Case 77"


def _read(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf8")


def _component(name: str):
    return st.components.v2.component(name, html=_read(f"{name}.html"), css=_read(f"{name}.css"), js=_read(f"{name}.js"))


_CITY, _BOARD = _component("city"), _component("board")
# st.html removes SVG, so drawings go through this one. It uses the page's own styles.
_DRAWING = st.components.v2.component("drawing", html="<div></div>", isolate_styles=False, js="""
export default ({ data, parentElement }) => {
  const root = parentElement.querySelector("div"); root.innerHTML = data;
  const box = root.firstElementChild, served = root.querySelector(".served");      // on a phone, start at the served model
  if (served) box.scrollLeft = served.getBoundingClientRect().left - box.getBoundingClientRect().left - box.clientWidth / 2 + 28;
}""")


_WAIT = st.components.v2.component("wait", html='<div class="wait"></div>', isolate_styles=False, js=_read("wait.js"))
_EARLY = st.components.v2.component("early", html="<i hidden></i>", isolate_styles=False, js=_read("early.js"))


def fetch_early() -> None:
    js = Path(st.__file__).parent / "static" / "static" / "js"
    _EARLY(data=[f.name for name in ("PlotlyChart", "DataFrame") for f in js.glob(f"{name}.*.js")], key="early")


def page_objects() -> dict[str, st.Page]:
    """Set by Home.py. Empty when a page runs alone, as in the tests."""
    return st.session_state.get("pages", {})


def go_to(page: str) -> None:
    if page in page_objects():
        st.switch_page(page_objects()[page])


def header(name: str, headline: str, intro: str, note: str | None = None) -> None:
    """The page name, then the conclusion as the headline."""
    with st.container(key="title"):
        st.html(f'<span class="name">{html.escape(name)}</span>')
        st.title(headline, anchor=False)
        st.markdown(intro)
        if note:
            st.caption(note)


def finding(text: str) -> None:
    with st.container(key=f"finding-{zlib.crc32(text.encode())}"):
        st.markdown(text)


def tape(text: str) -> None:
    with st.container(key=f"tape-{zlib.crc32(text.encode())}"):
        st.markdown(text)


def stamp(text: str, good: bool) -> None:
    st.html(f'<span class="stamp {"good" if good else "bad"}">{html.escape(text)}</span>')


def note(text: str) -> None:
    """One line of reading help, typed under a chart or a table. **Bold** marks the figure that matters."""
    st.html('<p class="note">' + re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(text, quote=False)) + "</p>")


def chart(fig: go.Figure, alt: str, reading: str = "") -> None:
    """A browser freezes for about 0.15 s per chart and a page has up to eleven, so only the first two are drawn at once.
    `drawn` holds the lines of the page whose charts are on the screen. Home.py empties it for every new page."""
    drawn, line = st.session_state.get("drawn"), sys._getframe(1).f_lineno
    if drawn is not None and len(drawn) < 2:
        drawn.add(line)
    _exhibit(fig, alt, line, drawn, [])
    if reading:
        note(reading)


@st.fragment
def _exhibit(fig: go.Figure, alt: str, line: int, drawn: set | None, waiting: list) -> None:
    """Runs again on its own only when its panel comes near the screen, and then draws the chart."""
    if waiting:
        drawn.add(line)
    if drawn is None or line in drawn:
        st.plotly_chart(fig, alt=alt, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})
    else:
        waiting.append(True)
        _WAIT(data=fig.layout.height, key=f"wait-{line}", on_near_change=lambda: None)


TERMS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1", "mcc": "MCC", "ece": "ECE", "psi": "PSI", "mae": "MAE", "rmse": "RMSE", "r2": "R²", "wape": "WAPE",
         "recall_pos": "Recall, high days", "recall_neg": "Recall, normal days", "lift_top10": "Lift, top 10%", "fit_seconds": "Training (s)", "latency_ms": "Scoring (ms)",
         "fp_rate": "False alarm rate", "fn_rate": "Miss rate", "tp": "True alarms", "fp": "False alarms", "fn": "Missed", "tn": "Left alone",
         "ci_low": "95% low", "ci_high": "95% high", "shap": "SHAP", "lisa": "LISA, level", "lisa_change": "LISA, change",
         "ks": "KS", "p_value": "p-value", "local_i": "Local Moran's I", "delta_roc_auc": "ROC-AUC difference", "delta": "Difference", "n": "Rows", "positive_rate": "High-crime share",
         "TMAX": "High (°F)", "TMIN": "Low (°F)", "PRCP": "Rain (in)", "SNOW": "Snow (in)", "AWND": "Wind (mph)", "first_of_month": "1st of month",
         "growth_pct": "Growth (%)", "change_pct": "Change (%)", "area_rank": "Rank", "previous_rank": "Rank a year before"}


def table(data, **kw) -> None:
    """A table with readable column names."""
    df = pd.DataFrame(data)
    names = [str(c) for c in (*df.columns, df.index.name) if c is not None]
    st.dataframe(df, column_config={c: TERMS.get(c, c[:1].upper() + c[1:].replace("_", " ")) for c in names}, placeholder="", **kw)


def clues(cards: list[tuple[str, str, str, str, bool]]) -> None:
    """Dark cards pinned to the opening scene: title, figure, text, stamp, and whether the stamp is good news."""
    st.html('<div class="clues">' + "".join(
        f'<article class="clue"><h3>{html.escape(title)}</h3><strong>{html.escape(figure)}</strong><p>{html.escape(text)}</p>'
        f'<span class="stamp {"good" if good else "bad"}">{html.escape(verdict)}</span></article>' for title, figure, text, verdict, good in cards) + "</div>")


def meter(value: float, cutoff: float, label: str) -> None:
    """A probability on a 0 to 100% scale with the decision cutoff marked."""
    st.html(f'<div class="meter" role="img" aria-label="{html.escape(label)}"><i style="width:{100 * value:.1f}%"></i>'
            f'<b style="left:{100 * cutoff:.1f}%"><span>Flag from {cutoff:.0%}</span></b></div>')


def next_page() -> None:
    """The story continues on the next page of the menu."""
    pages = list(page_objects().values())
    here = st.session_state.get("here")
    if here not in pages:
        return
    i = pages.index(here)
    with st.container(key="next", horizontal=True, horizontal_alignment="distribute" if i else "right"):
        if i:
            st.page_link(pages[i - 1], label=f"Back: {pages[i - 1].title}", icon=":material/arrow_back:")
        if i + 1 < len(pages):
            st.page_link(pages[i + 1], label=f"Next: {pages[i + 1].title}", icon=":material/arrow_forward:", icon_position="right")


def lineup(rows: list[tuple[str, float, bool]], unit: str) -> None:
    """Models as suspects against a height chart that starts at zero. `rows` holds name, score, is_served."""
    floor, top, step, width = 250, max(0.5, max(v for _, v, _ in rows) * 1.08), 0.1, 104
    total = 58 + width * len(rows)

    def y(v: float) -> float:
        return floor - 220 * v / top
    marks = "".join(f'<line x1="44" x2="{total}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text x="38" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>'
                    for v in np.arange(step, top, step))
    people = ""
    for i, (name, v, served) in enumerate(rows):
        x, head = 58 + width * (i + 0.5) - 8, y(v)
        people += (f'<g class="{"served" if served else "suspect"}"><title>{html.escape(name)}: {v:.3f} {unit}</title>'
                   f'<path class="who" d="M{x} {head}c11 0 16 8 15.500 19c-.5 9-3.500 15-8 19v7c2 5 8 7 15 9c9 3 13 9 14 19l2 {floor - head - 73:.1f}h-77l2-{floor - head - 73:.1f}c1-10 5-16 14-19c7-2 13-4 15-9v-7c-4.500-4-7.500-10-8-19c-.5-11 4.500-19 15.500-19z"/>'
                   f'<rect x="{x - 27}" y="{head + 78}" width="54" height="25"/><text x="{x}" y="{head + 96}" text-anchor="middle">{v:.3f}</text></g>')
    names = "".join(f"<li{' class=served' if s else ''}>{html.escape(n)}</li>" for n, _, s in rows)
    label = ", ".join(f"{n} {v:.3f}" for n, v, _ in rows)
    _DRAWING(data=f'<div class="lineup" tabindex="0" role="group" aria-label="Model line-up by {unit}"><div style="min-width:{total * 0.92:.0f}px">'
            f'<svg viewBox="0 0 {total} {floor}" role="img" aria-label="{html.escape(label)}"><g class="marks">{marks}</g>{people}</svg>'
            f'<ol style="padding-left:{100 * 50 / total:.1f}%">{names}</ol></div></div>', key="lineup")


def _rings(geometry: dict, project, gap: float) -> tuple[list, float, float]:
    """Outer rings for the 3D map: thinned, counterclockwise, pulled in a little so that streets show between the blocks."""
    parts = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    out, center, biggest = [], (0.0, 0.0), 0.0
    for part in parts:
        ring = [project(*p) for p in part[0][:-1]]
        kept = [ring[0]]
        for p in ring[1:]:
            if np.hypot(p[0] - kept[-1][0], p[1] - kept[-1][1]) > 0.012:
                kept.append(p)
        if len(kept) < 3:
            continue
        x, y = np.array(kept).T
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        area = cross.sum() / 2
        cx, cy = ((x + np.roll(x, -1)) * cross).sum() / (6 * area), ((y + np.roll(y, -1)) * cross).sum() / (6 * area)
        ring = np.column_stack([cx + (x - cx) * gap, cy + (y - cy) * gap])
        out.append((ring if area > 0 else ring[::-1]).round(4).tolist())
        if abs(area) > biggest:
            biggest, center = abs(area), (round(float(cx), 4), round(float(cy), 4))
    return out, *center


@st.cache_data(show_spinner=False)
def city_data(areas, monthly, weather, geo, start: str) -> dict:
    """Everything the 3D map draws: shapes in a unit square, 60 monthly levels per area, and the monthly temperature."""
    points = np.array([p for f in geo["features"] for part in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon"
                                                               else [f["geometry"]["coordinates"]]) for p in part[0]])
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    squeeze = np.cos(np.radians((y0 + y1) / 2))
    half = max((x1 - x0) * squeeze, y1 - y0) / 2

    def project(lon, lat):
        return (lon - (x0 + x1) / 2) * squeeze / half, (lat - (y0 + y1) / 2) / half
    wide = monthly.pivot(index="month", columns="community_area", values="crime_count").sort_index()
    temps = weather.assign(month=weather["date"].dt.to_period("M").dt.to_timestamp(), t=(weather["TMAX"] + weather["TMIN"]) / 2).groupby("month")["t"].mean()
    info = areas.set_index("community_area")
    shapes = []
    for f in geo["features"]:
        a = int(f["properties"]["community_area"])
        rings, cx, cy = _rings(f["geometry"], project, 0.95)
        shapes.append({"id": a, "name": info.loc[a, "name"], "change": round(float(info.loc[a, "change_pct"]), 1), "rings": rings, "cx": cx, "cy": cy,
                       "series": [round(float(v), 1) for v in wide[a]]})
    return {"areas": shapes, "months": [f"{m:%b %Y}" for m in wide.index], "city": [round(float(v), 1) for v in wide.sum(axis=1)],
            "temps": [round(float(v), 1) for v in temps.reindex(wide.index)], "start": [f"{m:%Y-%m}" for m in wide.index].index(start)}


def city(data: dict) -> int | None:
    """Returns the area whose file the visitor asked for."""
    return _CITY(data=data, key="city", on_open_change=lambda: None).open


def board(question: str, answer: str, cards: list[dict]) -> str | None:
    return _BOARD(data={"question": question, "answer": answer, "cards": cards}, key="board", on_open_change=lambda: None).open
