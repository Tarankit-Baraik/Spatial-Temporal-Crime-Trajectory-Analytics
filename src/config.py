"""Loads config.yaml and exposes it as CFG, plus the path and scope constants
that the loaders and notebooks import by name.

CRIME_CONFIG_OVERLAY may name a second YAML file whose keys are merged on top.
The fast pipeline run and the tests use it to redirect every path to scratch data.
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(overlay: str | None = None) -> dict:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
    if overlay:
        cfg = _merge(cfg, yaml.safe_load((ROOT / overlay).read_text(encoding="utf8")))
    return cfg


CFG = load_config(os.environ.get("CRIME_CONFIG_OVERLAY"))

# --- paths ---
DATA_DIR = ROOT / CFG["paths"]["data"]
DATA_RAW = DATA_DIR / "raw"
DATA_INTERIM = DATA_DIR / "interim"
DATA_PROCESSED = DATA_DIR / "processed"
MODELS_DIR = ROOT / CFG["paths"]["models"]
ARTIFACTS_DIR = ROOT / CFG["paths"]["artifacts"]
OUTPUTS_DIR = ROOT / "outputs"

# --- scope and sources ---
START_DATE = CFG["scope"]["start_date"]
END_DATE = CFG["scope"]["end_date"]
CHICAGO_CRIME_DATASET_ID = CFG["sources"]["crime_dataset_id"]
CHICAGO_SOCRATA_DOMAIN = CFG["sources"]["socrata_domain"]
NOAA_STATION_ID = CFG["sources"]["noaa_station_id"]

# --- modeling ---
TARGET_PERCENTILE = CFG["target"]["percentile"]
RANDOM_STATE = CFG["seed"]

# Year splits of the original project; the baseline stage still uses them.
TRAIN_YEARS = (2021, 2022)
VALIDATION_YEARS = (2023,)
TEST_YEARS = (2024, 2025)

FEATURE_GROUPS: dict[str, list[str]] = CFG["features"]["groups"]
CANDIDATE_GROUPS: dict[str, list[str]] = CFG["features"]["candidate_groups"]
FEATURES: list[str] = [f for g in FEATURE_GROUPS.values() for f in g]
