"""The app's only door to data: cached artifact reads and the served model."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # `streamlit run` only adds app/

from src import artifacts  # noqa: E402
from src.config import CFG, FEATURE_GROUPS, FEATURES  # noqa: E402,F401
from src.models import predict  # noqa: E402

HORIZON_LABELS = {8: "8 days ahead (deployable)", 1: "1 day ahead (comparison only)"}


@st.cache_data(show_spinner=False)
def _read(name: str, modified: float):
    return artifacts.load(name)


def load(name: str):
    path = artifacts.ARTIFACTS_DIR / name
    return _read(name, path.stat().st_mtime if path.exists() else 0.0)


@st.cache_resource(show_spinner="Loading model")
def bundle() -> predict.Bundle:
    return predict.load_bundle()


@st.cache_data(show_spinner=False)
def adjacency() -> pd.DataFrame:
    a = load("adjacency.json")
    return pd.DataFrame(a["matrix"], index=a["areas"], columns=a["areas"])


def area_names() -> dict[int, str]:
    a = load("areas.parquet")
    return dict(zip(a["community_area"].astype(int), a["name"]))


def page(title: str, intro: str) -> dict:
    """Shared page header. Returns meta.json. Stops with instructions when nothing was built yet."""
    st.set_page_config(page_title=f"{title} | Chicago crime analytics", layout="wide")
    st.title(title)
    try:
        meta = load("meta.json")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    st.write(intro)
    if meta["synthetic"]:
        st.warning("Synthetic test data. These numbers say nothing about Chicago.")
    st.caption(f"Precomputed {meta['generated_at'][:10]} from data through {meta['data_through']} "
               f"(snapshot {meta['snapshot_id']}, model {meta['model_version']}). Not live.")
    return meta


def shap_note(unit: str) -> str:
    note = "Red pushes the prediction up, blue pushes it down. The axis does not start at zero."
    if unit == "log expected count":
        note += (" The model predicts a number of crimes, and these values explain that number. The chance of a high-crime day "
                 "also depends on the area's own limit, so a busy area can have a high expected count and an ordinary chance.")
    return note


def pick_horizon() -> int:
    options = [h for h in HORIZON_LABELS if h in CFG["horizons"]]
    return st.radio("Forecast horizon", options, format_func=HORIZON_LABELS.get, horizontal=True)


def pick_models(available: list[str], horizon: int, labels: dict[str, str], key: str = "models") -> list[str]:
    s = load("selection.json")["horizons"][str(horizon)]
    default = [m for m in dict.fromkeys([s["champion"], s["served"], "legacy_rf", "poisson_window"]) if m in available]
    return st.multiselect("Models", available, default=default, format_func=lambda m: labels.get(m, m), key=key)
