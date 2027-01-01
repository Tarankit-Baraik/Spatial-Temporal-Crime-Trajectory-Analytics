"""End to end on synthetic data: pipeline, artifact contract, inference parity, every app page."""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built():
    """Runs the fast pipeline once. Delete build/ to force a rebuild."""
    from src import cli
    from src.config import ARTIFACTS_DIR
    assert "build" in ARTIFACTS_DIR.parts, "tests must never write real artifacts"
    if not (ARTIFACTS_DIR / "meta.json").exists():
        cli.main(["run", "--fast"])
    return ARTIFACTS_DIR


@pytest.fixture(scope="module")
def serving(built):
    from src.artifacts import load
    from src.models.predict import load_bundle
    adj = load("adjacency.json")
    return (load_bundle(), load("history.parquet"), load("weather.parquet"),
            pd.DataFrame(adj["matrix"], index=adj["areas"], columns=adj["areas"]))


def test_every_artifact_meets_the_contract(built):
    from src.artifacts import validate_all
    assert validate_all() > 0


def test_malformed_artifact_fails(built, monkeypatch, tmp_path):
    from src import artifacts
    monkeypatch.setattr(artifacts, "ARTIFACTS_DIR", tmp_path)
    with pytest.raises(ValueError, match="missing"):
        artifacts.save("gate.json", {"wrong": 1})
    bad = pd.DataFrame({c: [0.5] for c in artifacts.CONTRACT["benchmark.parquet"]}).assign(roc_auc=1.7)
    with pytest.raises(ValueError, match="outside"):
        artifacts.save("benchmark.parquet", bad)


def test_app_prediction_equals_pipeline_prediction(serving):
    """The what-if path and the benchmark must give the same probability for the same day."""
    from src.config import DATA_PROCESSED
    from src.models.predict import feature_row, predict_row
    b = serving[0]
    preds = pd.read_parquet(DATA_PROCESSED / f"test_h{b.horizon}.parquet")
    preds = preds[preds["model"] == b.classifier.name]
    for _, r in preds.sample(5, random_state=0).iterrows():
        row = feature_row(*serving, r["community_area"], r["date"])
        out = predict_row(b, row)
        assert out["probability"] == pytest.approx(r["p"], abs=1e-4)
        assert out["interval"][0] <= out["expected_count"] <= out["interval"][1]
        # Contributions add up to the model's raw output.
        raw = b.classifier.predict(row).iloc[0]
        expected = np.log(raw["mu"]) if b.classifier.name == "lightgbm_count" else np.log(raw["p"] / (1 - raw["p"]))
        assert out["base"] + out["contributions"]["shap"].sum() == pytest.approx(expected, abs=1e-3)


def test_weather_check_starts_from_the_benchmark_score(serving):
    from src.artifacts import load
    b, w, bench = serving[0], load("weather_check.json"), load("benchmark.parquet")
    row = bench[(bench["horizon"] == b.horizon) & (bench["split"] == "test") & (bench["model"] == b.classifier.name)].iloc[0]
    assert w["recorded"]["pr_auc"] == pytest.approx(row["pr_auc"], abs=1e-5)
    assert w["recorded"]["brier"] == pytest.approx(row["brier"], abs=1e-5)
    assert w["seasonal_average"] != w["recorded"]


def test_inference_rejects_bad_input(serving):
    from src.models.predict import feature_row
    ok = {"TMAX": 50, "TMIN": 40, "PRCP": 0, "SNOW": 0, "AWND": 8}
    with pytest.raises(ValueError, match="Unknown community area"):
        feature_row(*serving, 999, "2025-06-01")
    with pytest.raises(ValueError, match="too far"):
        feature_row(*serving, 1, "2026-06-01")
    with pytest.raises(ValueError, match="daily low"):
        feature_row(*serving, 1, "2025-06-01", day_weather=ok | {"TMIN": 60})
    with pytest.raises(ValueError, match="plausible"):
        feature_row(*serving, 1, "2025-06-01", day_weather=ok | {"PRCP": -1})
    assert len(feature_row(*serving, 1, "2026-01-08", day_weather=ok)) == 1     # a real forecast, 8 days past the data


def test_changed_raw_file_is_detected(monkeypatch, tmp_path):
    from src.data import snapshot
    f = tmp_path / "raw.bin"
    f.write_bytes(b"first")
    monkeypatch.setattr(snapshot, "DATA_DIR", tmp_path)
    monkeypatch.setattr(snapshot, "MANIFEST", tmp_path / "snapshot.json")
    monkeypatch.setattr(snapshot, "RAW_FILES", {"crime": f})
    snapshot.verify_snapshot()
    f.write_bytes(b"second")
    with pytest.raises(ValueError, match="differ"):
        snapshot.verify_snapshot()


PAGES = sorted(p.relative_to(ROOT).as_posix() for p in [ROOT / "app" / "Home.py", *(ROOT / "app" / "views").glob("*.py")])


@pytest.mark.parametrize("page", PAGES)
def test_app_page_renders(built, page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not at.exception, at.exception[0].message
    assert at.title


def _run(page):
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "views" / page), default_timeout=60).run()


def test_threshold_that_flags_nothing(built):
    at = _run("5_Errors.py")
    at.slider[0].set_value(0.98).run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Days flagged").value in ("0.0%", "0.1%")


def test_every_model_opens_on_the_error_page(built):
    from src.models.zoo import MODELS
    at = _run("5_Errors.py")
    at.radio[0].set_value(1).run()
    assert not at.exception
    for model in MODELS:
        at.selectbox[0].select(model).run()
        assert not at.exception, (model, at.exception[0].message)


def test_what_if_reacts_and_rejects_impossible_weather(built):
    at = _run("7_What_if.py")

    def expected():
        return float(next(m for m in at.metric if m.label == "Expected crimes").value)
    before = expected()
    at.slider[0].set_value(200)
    at.button[0].click().run()
    assert not at.exception and expected() > before
    next(n for n in at.number_input if n.label.startswith("Low")).set_value(90.0)
    at.button[0].click().run()
    assert not at.exception and "daily low" in at.error[0].value


def test_an_update_of_the_running_server_replaces_old_modules(built):
    """The host swaps the files under a running process. The old `ui` in memory once broke every page."""
    code = """
import sys, types
from streamlit.testing.v1 import AppTest
old = sys.modules["ui"] = types.ModuleType("ui")
old.__file__ = sys.argv[1]
at = AppTest.from_file(sys.argv[2], default_timeout=60).run()
assert not at.exception, at.exception[0].message
assert sys.modules["ui"] is not old
"""
    done = subprocess.run([sys.executable, "-c", code, str(ROOT / "app" / "ui.py"), str(ROOT / "app" / "Home.py")],
                          cwd=ROOT, env={**os.environ, "CASE_VERSION": "older"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]


def test_every_card_on_the_board_opens_a_page(built, monkeypatch):
    """A card names its page by the menu title. A typo would make it a dead click."""
    import ui
    from streamlit.testing.v1 import AppTest
    cards = []
    monkeypatch.setattr(ui, "board", lambda question, answer, c: cards.extend(c))
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=60).run()
    assert not at.exception and len(cards) == 8
    titles = set(at.session_state["pages"])
    assert {c["page"] for c in cards} | {"Map and areas"} <= titles


def test_charts_further_down_wait_and_stay_drawn(built):
    """In the app only the first two charts of a page are drawn at once. An option must not empty the ones already drawn."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=60).run()
    at.switch_page("views/8_Crime_patterns.py").run()
    assert not at.exception and len(at.get("plotly_chart")) == 2
    at.session_state["drawn"].update(range(1000))  # as if every panel had been scrolled into view
    at.run()
    assert not at.exception and len(at.get("plotly_chart")) > 8


def test_page_without_results_explains_how_to_build_them(built, monkeypatch, tmp_path):
    from src import artifacts
    monkeypatch.setattr(artifacts, "ARTIFACTS_DIR", tmp_path)
    at = _run("5_Errors.py")
    assert not at.exception and "src.cli run" in at.error[0].value


def test_year_labels_are_names_not_numbers():
    """Otherwise Plotly labels only every second year on a phone."""
    import charts
    years = pd.DataFrame({"year": ["2021", "2022"], "rate": [1.0, 2.0]})
    assert charts.bar(years, "year", "rate", "", "").layout.xaxis.type == "category"
    assert charts.line(years, "year", "rate", "", "").layout.xaxis.type == "category"


def test_every_texture_in_the_styles_exists():
    """A wrong path would only show as a missing background."""
    css = "".join(p.read_text(encoding="utf8") for p in (ROOT / "app" / "assets").glob("*.css"))
    used = set(re.findall(r"url\(app/static/([\w.]+)\)", css))
    assert used == {p.name for p in (ROOT / "app" / "static").iterdir()}
    assert "enableStaticServing = true" in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf8")
