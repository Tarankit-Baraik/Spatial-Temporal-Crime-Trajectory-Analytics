"""Entry point: streamlit run app/Home.py. Sets up the theme and the menu, then runs the chosen page.
The pages are in app/views: Streamlit serves a folder named "pages" by itself, without this file and its theme."""
import os
import sys
from pathlib import Path

import streamlit as st

# The host pulls new code into the running server, where old helper modules and cached results would meet the new pages.
# CASE_VERSION=fixed turns this off. The tests need it, because they patch modules.
ROOT = Path(__file__).resolve().parents[1]
CODE = (str(ROOT / "app"), str(ROOT / "src"))
version = str(max(f.stat().st_mtime for folder in ("app", "src", "artifacts") for f in (ROOT / folder).rglob("*.*") if "__pycache__" not in f.parts))
if os.environ.get("CASE_VERSION") not in (version, "fixed"):
    os.environ["CASE_VERSION"] = version
    for name, module in list(sys.modules.items()):
        if name != "__main__" and (getattr(module, "__file__", None) or "").startswith(CODE):
            del sys.modules[name]
    st.cache_data.clear()
    st.cache_resource.clear()

import data_access as da  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title=ui.SITE, page_icon=str(ui.ASSETS / "logo.svg"), layout="wide", initial_sidebar_state=212)
st.html(ui.ASSETS / "style.css")
st.logo(str(ui.ASSETS / "logo.svg"), size="large")


def page(file: str, title: str, icon: str, **kw) -> st.Page:
    return st.Page(f"views/{file}.py", title=title, icon=f":material/{icon}:", **kw)


MENU = {
    "Open the case": [page("0_Overview", "Overview", "folder_open", default=True)],
    "Gather the evidence": [page("2_Data_quality", "Data quality", "fact_check", url_path="Data_quality"),
                            page("8_Crime_patterns", "Crime patterns", "schedule", url_path="Crime_patterns"),
                            page("9_Weather", "Weather", "thermostat", url_path="Weather"),
                            page("3_Space", "Map and areas", "map", url_path="Space"),
                            page("1_Distributions", "Distributions", "fingerprint", url_path="Distributions")],
    "Question the models": [page("4_Benchmark", "Model line-up", "groups", url_path="Benchmark"),
                            page("5_Errors", "Wrong calls", "notification_important", url_path="Errors"),
                            page("6_Explanations", "Explanations", "search", url_path="Explanations")],
    "Test a hunch": [page("7_What_if", "What if", "tune", url_path="What_if")],
    "Close the case": [page("10_Method", "Method and limits", "gavel", url_path="Method")],
}
here = st.navigation(MENU, expanded=True)
ui.fetch_early()
da.warm_up()
st.session_state["pages"] = {p.title: p for section in MENU.values() for p in section}
if st.session_state.get("here") != here.title:
    st.session_state["drawn"] = set()
st.session_state["here"] = here.title
here.run()
