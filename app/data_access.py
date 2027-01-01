"""The app's only door to data: cached artifact reads and the served model."""
import importlib
import sys
import threading
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # `streamlit run` only adds app/

import charts  # noqa: E402
import ui  # noqa: E402
from src import artifacts  # noqa: E402
from src.config import CFG, FEATURES  # noqa: E402,F401

HORIZON_LABELS = {8: "8 days ahead (deployable)", 1: "1 day ahead (comparison only)"}


@st.cache_data(show_spinner=False)
def _read(name: str, modified: float):
    return artifacts.load(name)


def load(name: str):
    """Stops the page with instructions when the results were not built yet."""
    path = artifacts.ARTIFACTS_DIR / name
    try:
        return _read(name, path.stat().st_mtime if path.exists() else 0.0)
    except FileNotFoundError as e:
        st.title(ui.SITE)
        st.error(str(e))
        st.stop()


@st.cache_resource(show_spinner="Loading the model")
def bundle():
    from src.models import predict      # pulls in scikit-learn and LightGBM, which only one page needs
    return predict.load_bundle()


@st.cache_resource(show_spinner=False)
def warm_up() -> None:
    """Once per server: import the model's libraries behind the first page, so that nobody waits 10 s on "What if"."""
    timer = threading.Timer(4, importlib.import_module, ["src.models.predict"])
    timer.daemon = True
    timer.start()


@st.cache_data(show_spinner=False)
def adjacency() -> pd.DataFrame:
    a = load("adjacency.json")
    return pd.DataFrame(a["matrix"], index=a["areas"], columns=a["areas"])


def area_names() -> dict[int, str]:
    a = load("areas.parquet")
    return dict(zip(a["community_area"].astype(int), a["name"]))


def meta() -> dict:
    m = load("meta.json")
    if m["synthetic"]:
        st.warning("Synthetic test data. These numbers say nothing about Chicago.")
    return m


def source(m: dict) -> str:
    return f"Precomputed {m['generated_at'][:10]} from data through {m['data_through']} (snapshot {m['snapshot_id']}, model {m['model_version']}). Not live."


def page(name: str, headline: str, intro: str) -> dict:
    """Shared page header. Returns meta.json."""
    st.set_page_config(page_title=f"{name} | {ui.SITE}", layout="wide")
    m = meta()
    ui.header(name, headline, intro, source(m))
    return m


def shap_note(unit: str) -> str:
    note = "Red pushes the prediction up, blue pushes it down. The axis does not start at zero."
    if unit == "log expected count":
        note += (" The model predicts a number of crimes, and these values explain that number. The chance of a high-crime day "
                 "also depends on the area's own limit, so a busy area can have a high expected count and an ordinary chance.")
    return note


def push_note(parts: pd.DataFrame) -> str:
    """The strongest push in each direction, from a table with feature and shap."""
    p = parts.sort_values("shap")
    return f"Strongest push up: **{charts.feature_name(p['feature'].iloc[-1])}**. Strongest push down: **{charts.feature_name(p['feature'].iloc[0])}**."


def pick_horizon() -> int:
    options = [h for h in HORIZON_LABELS if h in CFG["horizons"]]
    return st.radio("Forecast horizon", options, format_func=HORIZON_LABELS.get, horizontal=True)


def pick_models(available: list[str], horizon: int, labels: dict[str, str], key: str = "models") -> list[str]:
    s = load("selection.json")["horizons"][str(horizon)]
    default = [m for m in dict.fromkeys([s["champion"], s["served"], "legacy_rf", "poisson_window"]) if m in available]
    return st.multiselect("Models", available, default=default, format_func=lambda m: labels.get(m, m), key=key)
