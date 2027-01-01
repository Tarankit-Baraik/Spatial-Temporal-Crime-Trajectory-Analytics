import re

import pandas as pd
import streamlit as st

import charts
import data_access as da
import ui
from src.config import ROOT

meta = da.page("Method and limits", "How the case was built, and where it stops",
               "Every step from raw reports to the published model, the rules that were fixed in advance, and the full documentation.")
cfg, base, gate = da.CFG, da.load("baseline.json"), da.load("gate.json")["horizons"]
audit, choice = da.load("data_quality.json")["cleaning_audit"], da.load("selection.json")
served = choice["horizons"][str(meta["serving"]["horizon"])]

st.header("The investigation, step by step")
STEPS = [
    ("Secure the evidence", f"{audit['crime']['raw_rows']:,} crime reports, daily weather from O'Hare and the area boundaries are frozen. Checksums stop the pipeline when a file changes."),
    ("Clean it", f"{audit['crime']['raw_rows'] - audit['crime']['final_rows']:,} rows are dropped. Days without crime stay as zeros, which gives {audit['area_days']:,} area-days."),
    ("Define a busy day", f"A day is high when its count is above the area's own {cfg['target']['percentile']:.0%} quantile of 2021 and 2022."),
    ("Repeat the old result", f"The original Random Forest is rebuilt first. Test ROC-AUC {base['reproduced']['test_roc_auc']:.3f}"
                              + (f" against {base['expected']['test_roc_auc']:.3f} published." if base["expected"] else ".")),
    ("Build clues without peeking", f"{len(da.FEATURES)} features in {len(cfg['features']['groups'])} groups. Nothing newer than {meta['serving']['horizon']} days is used, because the city publishes about a week late. Tests check this."),
    ("Tune and compare", f"Nine models on four time windows in 2022 and 2023, with up to {cfg['tuning']['n_trials']} trials for each boosted model."),
    ("Choose by a fixed rule", f"Both classes need a recall of at least {choice['rule']['min_class_recall']:.2f} in every window. Then the highest mean PR-AUC wins: {charts.MODEL_LABELS[served['champion']]}."),
    ("Open the test years once", f"2024 and 2025 are scored after the choice. The gain over the original model is {gate[str(meta['serving']['horizon'])]['served']['versus']['legacy_rf']['pr_auc']['delta']:+.3f} PR-AUC."),
    ("Question the result", "Ablation, SHAP, errors by area and season, ageing per quarter, one cutoff per area, and a run without the day's weather."),
]
st.html("<ol class='steps'>" + "".join(f"<li><strong>{a}</strong>{b}</li>" for a, b in STEPS) + "</ol>")

st.header("What the model can see")
groups = pd.DataFrame([{"group": g, "features": len(f), "names": ", ".join(map(charts.feature_name, f))} for g, f in cfg["features"]["groups"].items()])
ui.table(groups, hide_index=True)
ui.note(f"**{groups.loc[groups['features'].idxmax(), 'group'].capitalize()}** is the largest group with {groups['features'].max()} of {groups['features'].sum()} features. Arrests are left out on purpose: they are recorded after the crime.")
with st.expander("Feature names in the code and in this site"):
    ui.table(pd.DataFrame([(f, charts.feature_name(f), g) for g, fs in cfg["features"]["groups"].items() for f in fs], columns=["code", "site", "group"]), hide_index=True)
left, right = st.columns(2)
with left:
    st.subheader("The original model, rebuilt")
    ui.table(pd.DataFrame({"measure": ["Rows", "Test ROC-AUC", "Test F1"],
                               "published": [f"{base['expected'][k]:,}" if base["expected"] else "" for k in ("rows", "test_roc_auc", "test_f1")],
                               "rebuilt": [f"{base['reproduced']['rows']:,}", *(f"{base['reproduced'][k]:.4f}" for k in ("test_roc_auc", "test_f1"))]}), hide_index=True)
    ui.stamp("Reproduced" if base["passed"] else "Not reproduced", base["passed"])
with right:
    st.subheader("Chain of custody")
    ui.table(pd.DataFrame([{"file": k, "retrieved": v["retrieved"], "MB": round(v["bytes"] / 1e6, 2), "SHA-256": v["sha256"]} for k, v in meta["snapshot"].items()]), hide_index=True)
    ui.note("The same files with the same checksums lead to the same results, so anyone can reopen the case.")
    st.caption(f"Results built from code version {meta['git_commit']}.")

st.header("The full file")
DOCS = {"Findings": "findings", "Limitations": "limitations", "Model card": "model_card", "Methodology": "methodology", "Modeling": "modeling", "Data dictionary": "data_dictionary"}
REPO = "https://github.com/Tarankit-Baraik/Spatial-Temporal-Crime-Trajectory-Analytics/blob/main/"
for tab, file in zip(st.tabs(list(DOCS), on_change="rerun", key="doc"), DOCS.values()):
    if tab.open:
        text = (ROOT / "docs" / f"{file}.md").read_text(encoding="utf8")
        text = re.sub(r"\]\(\.\./", f"]({REPO}", text)
        text = re.sub(r"\]\((?!http|#)", f"]({REPO}docs/", text)
        tab.markdown(re.sub(r"^(#+) ", r"##\1 ", text, flags=re.M))       # the page already has its own title
ui.tape("**Do not use this model to direct policing, or to judge areas or people.** The data records where crime is reported and policed. "
        "A model trained on it sends attention back to the same places.")
ui.next_page()
