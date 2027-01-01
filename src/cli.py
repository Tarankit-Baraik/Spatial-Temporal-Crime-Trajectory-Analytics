"""Command line entry point.

  python -m src.cli download            fetch raw data (only if absent)
  python -m src.cli run                 full pipeline on the real data
  python -m src.cli run --stage tune    one stage (repeatable)
  python -m src.cli run --fast          whole pipeline on synthetic data in build/
"""
import argparse
import os

STAGE_NAMES = ["clean", "baseline", "explore", "tune", "benchmark", "ablation", "diagnose", "insights", "finalize"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    run = sub.add_parser("run")
    run.add_argument("--stage", action="append", choices=STAGE_NAMES)
    run.add_argument("--fast", action="store_true")
    args = parser.parse_args(argv)

    if getattr(args, "fast", False):
        os.environ["CRIME_CONFIG_OVERLAY"] = "config.fast.yaml"     # must be set before src.config is imported

    if args.command == "download":
        from src.data.crime_loader import load_crime_data, save_raw_crime
        from src.data.geo_loader import load_or_fetch_boundaries
        from src.data.snapshot import RAW_FILES, verify_snapshot
        from src.data.weather_loader import load_weather_data, save_raw_weather
        if not RAW_FILES["crime"].exists():
            save_raw_crime(load_crime_data())
        if not RAW_FILES["weather"].exists():
            save_raw_weather(load_weather_data())
        load_or_fetch_boundaries()
        verify_snapshot()
        return

    if args.fast:
        from src.data.snapshot import MANIFEST, RAW_FILES
        from src.data.synthetic import write_synthetic_raw
        if not all(p.exists() for p in RAW_FILES.values()):
            write_synthetic_raw()
            MANIFEST.unlink(missing_ok=True)
    from src.pipeline import run as run_stages
    run_stages(args.stage or STAGE_NAMES)


if __name__ == "__main__":
    main()
