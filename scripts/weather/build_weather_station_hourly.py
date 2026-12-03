"""Build the causal Gate 4 conditioned weather station cube."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from bayes_demand_fcst.weather import build_weather_station_hourly
from bayes_demand_fcst.weather.conditioned_store import CONDITIONED_VARIABLES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLEAN_DIR = PROJECT_ROOT / "data/interim/weather_irregular_clean"
DEFAULT_PRIMARY_DIR = PROJECT_ROOT / "data/interim/weather_primary_hourly"
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "data/interim/weather_calibration"
DEFAULT_STATIONS = PROJECT_ROOT / "data/interim/station_metadata/station_metadata.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/interim/weather_station_hourly"


def parse_utc_datetime(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    offset = parsed.utcoffset()
    if offset is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    if offset.total_seconds() != 0.0:
        raise argparse.ArgumentTypeError("timestamp must be in UTC")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--primary-dir", type=Path, default=DEFAULT_PRIMARY_DIR)
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR)
    parser.add_argument("--stations", type=Path, default=DEFAULT_STATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--variables", nargs="+", default=list(CONDITIONED_VARIABLES))
    parser.add_argument("--year-months", nargs="+", default=None)
    parser.add_argument("--start-utc", type=parse_utc_datetime, default=None)
    parser.add_argument("--end-utc", type=parse_utc_datetime, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_weather_station_hourly(
        clean_dir=args.clean_dir,
        primary_dir=args.primary_dir,
        calibration_dir=args.calibration_dir,
        station_metadata_path=args.stations,
        output_dir=args.output,
        variables=tuple(args.variables),
        year_months=tuple(args.year_months) if args.year_months is not None else None,
        start_utc=args.start_utc,
        end_utc=args.end_utc,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
