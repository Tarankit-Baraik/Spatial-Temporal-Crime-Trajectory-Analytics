"""Pins the raw files. The city revises old records, so a later download of the
same dates differs. Results are only comparable against the same snapshot."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import DATA_DIR, DATA_RAW

MANIFEST = DATA_DIR / "snapshot.json"
RAW_FILES = {
    "crime": DATA_RAW / "crime" / "crime_raw_2021_2025.parquet",
    "weather": DATA_RAW / "weather" / "weather_raw_2021_2025.parquet",
    "boundaries": DATA_RAW / "geo" / "community_areas.geojson",
}


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_manifest() -> dict:
    files = {k: {"path": p.relative_to(DATA_DIR).as_posix(), "bytes": p.stat().st_size, "sha256": _sha256(p),
                 "retrieved": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).date().isoformat()}
             for k, p in RAW_FILES.items()}
    MANIFEST.write_text(json.dumps(files, indent=2) + "\n", encoding="utf8")
    return files


def verify_snapshot() -> dict:
    """Returns the manifest. Raises if a raw file is missing or no longer matches it."""
    missing = [str(p) for p in RAW_FILES.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Raw files missing: {missing}. Run `python -m src.cli download` first.")
    if not MANIFEST.exists():
        return write_manifest()
    files = json.loads(MANIFEST.read_text(encoding="utf8"))
    changed = [k for k, p in RAW_FILES.items() if _sha256(p) != files[k]["sha256"]]
    if changed:
        raise ValueError(f"Raw files differ from {MANIFEST.name}: {changed}. Results would not be comparable. "
                         f"Delete {MANIFEST} to pin the new files on purpose.")
    return files


def snapshot_id(files: dict) -> str:
    return hashlib.sha256("".join(files[k]["sha256"] for k in sorted(files)).encode()).hexdigest()[:12]
