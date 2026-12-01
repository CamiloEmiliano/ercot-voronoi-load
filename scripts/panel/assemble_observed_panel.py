"""Assemble canonical UTC ERCOT load and regional weather observations."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from bayes_demand_fcst.spatial import ERCOT_WEATHER_ZONES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOAD = PROJECT_ROOT / "data/interim/load_hourly"
DEFAULT_WEATHER = PROJECT_ROOT / "data/interim/weather_regional_hourly"
DEFAULT_ZONE_WEATHER = PROJECT_ROOT / "data/interim/weather_zone_hourly"
DEFAULT_FUEL_MIX = PROJECT_ROOT / "data/interim/fuel_mix_hourly"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/processed/ercot_hourly_panel"
EXPECTED_WEATHER_SCOPES = tuple(zone.value for zone in ERCOT_WEATHER_ZONES)


def parquet_files(directory: Path) -> tuple[Path, ...]:
    return tuple(sorted(directory.rglob("*.parquet"))) if directory.is_dir() else ()


def _read_dataset(directory: Path, label: str) -> pd.DataFrame:
    paths = parquet_files(directory)
    if not paths:
        raise FileNotFoundError(f"No {label} Parquet files found under {directory}")
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)


def _validate_utc(frame: pd.DataFrame, label: str) -> pd.Series:
    parsed = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{label} contains invalid timestamp_utc values")
    return parsed


def _pivot_fuel_mix_hourly(fuel_mix: pd.DataFrame) -> pd.DataFrame:
    """Pivot long-form hourly fuel mix into one UTC row per hour with signed MWh columns."""
    missing = sorted({"timestamp_utc", "fuel_type", "generation_mwh"} - set(fuel_mix.columns))
    if missing:
        raise ValueError(f"Hourly fuel mix is missing columns: {', '.join(missing)}")
    work = fuel_mix.copy()
    work["timestamp_utc"] = _validate_utc(work, "Hourly fuel mix")
    work["generation_mwh"] = pd.to_numeric(work["generation_mwh"], errors="raise")
    if work.duplicated(["timestamp_utc", "fuel_type"]).any():
        raise ValueError("Hourly fuel mix contains duplicate (timestamp_utc, fuel_type) values")

    wide = work.pivot(index="timestamp_utc", columns="fuel_type", values="generation_mwh")
    wide.columns = [
        f"fuel_{str(col).strip().lower().replace('-', '_')}_mwh" for col in wide.columns
    ]
    # Total generation across reported fuels for that hour; NaN if every fuel is NaN or incomplete-hour fuels are NaN.
    fuel_cols = list(wide.columns)
    wide["fuel_total_mwh"] = wide[fuel_cols].sum(axis=1, skipna=True, min_count=1)
    if "observed_intervals" in work.columns:
        min_obs = work.groupby("timestamp_utc")["observed_intervals"].min()
        wide.loc[min_obs < 4, "fuel_total_mwh"] = float("nan")
    return wide.reset_index()


def _pivot_zone_weather_hourly(zone_weather: pd.DataFrame) -> pd.DataFrame:
    missing = sorted({"timestamp_utc", "scope"} - set(zone_weather.columns))
    if missing:
        raise ValueError(f"Zonal weather is missing columns: {', '.join(missing)}")
    work = zone_weather.copy()
    work["timestamp_utc"] = _validate_utc(work, "Zonal weather")
    work["scope"] = work["scope"].astype("string").str.strip().str.lower()
    if work.duplicated(["timestamp_utc", "scope"]).any():
        raise ValueError("Zonal weather contains duplicate (timestamp_utc, scope) values")

    expected_scopes = set(EXPECTED_WEATHER_SCOPES)
    observed_scopes = set(work["scope"].dropna())
    missing_scopes = sorted(expected_scopes - observed_scopes)
    unexpected_scopes = sorted(observed_scopes - expected_scopes)
    if missing_scopes or unexpected_scopes:
        details = []
        if missing_scopes:
            details.append("missing scopes: " + ", ".join(missing_scopes))
        if unexpected_scopes:
            details.append("unexpected scopes: " + ", ".join(unexpected_scopes))
        raise ValueError("Zonal weather has invalid scope coverage; " + "; ".join(details))
    if work["scope"].isna().any() or (work.groupby("timestamp_utc")["scope"].nunique() != 8).any():
        raise ValueError("Zonal weather must contain all eight weather zones for every timestamp")

    value_columns = [column for column in work.columns if column not in {"timestamp_utc", "scope"}]
    if not value_columns:
        raise ValueError("Zonal weather contains no value columns")
    wide_columns: dict[str, pd.Series] = {}
    for column in value_columns:
        pivoted = work.pivot(index="timestamp_utc", columns="scope", values=column)
        for scope in EXPECTED_WEATHER_SCOPES:
            base_name = column.removesuffix("_regional")
            output_name = f"{base_name}_{scope}"
            if output_name in wide_columns:
                raise ValueError(f"Zonal weather produces duplicate output column: {output_name}")
            wide_columns[output_name] = pivoted[scope]
    timestamps = pd.DatetimeIndex(sorted(work["timestamp_utc"].unique()), name="timestamp_utc")
    return pd.DataFrame(wide_columns, index=timestamps).reset_index()


def assemble_panel(
    load: pd.DataFrame,
    weather: pd.DataFrame,
    fuel_mix: pd.DataFrame | None = None,
    zone_weather: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and one-to-one join canonical load, regional weather, and optional hourly fuel mix."""
    missing_load = sorted({"timestamp_utc", "load_mw"} - set(load.columns))
    if missing_load:
        raise ValueError(
            "Canonical load is missing columns: "
            + ", ".join(missing_load)
            + "; resolve Phase 3 timestamp and unit semantics before Phase 6"
        )
    if "timestamp_utc" not in weather.columns:
        raise ValueError("Regional weather is missing column: timestamp_utc")
    load = load.copy()
    weather = weather.copy()
    load["timestamp_utc"] = _validate_utc(load, "Canonical load")
    weather["timestamp_utc"] = _validate_utc(weather, "Regional weather")
    load["load_mw"] = pd.to_numeric(load["load_mw"], errors="raise")
    if load["timestamp_utc"].duplicated().any():
        raise ValueError("Canonical load contains duplicate timestamp_utc values")
    if weather["timestamp_utc"].duplicated().any():
        raise ValueError("Regional weather contains duplicate timestamp_utc values")

    panel = load.merge(weather, on="timestamp_utc", how="inner", validate="one_to_one", sort=True)
    zone_wide: pd.DataFrame | None = None
    if zone_weather is not None:
        zone_wide = _pivot_zone_weather_hourly(zone_weather)
        panel = panel.merge(zone_wide, on="timestamp_utc", how="inner", validate="one_to_one", sort=True)
    if fuel_mix is not None:
        fuel_wide = _pivot_fuel_mix_hourly(fuel_mix)
        panel = panel.merge(fuel_wide, on="timestamp_utc", how="left", validate="one_to_one", sort=True)
    report: dict[str, Any] = {
        "load_rows": int(len(load)),
        "weather_rows": int(len(weather)),
        "panel_rows": int(len(panel)),
        "load_timestamps_without_weather": int(len(load) - panel["timestamp_utc"].isin(weather["timestamp_utc"]).sum()),
        "weather_timestamps_without_load": int(len(weather) - panel["timestamp_utc"].isin(load["timestamp_utc"]).sum()),
        "timestamp_min_utc": None if panel.empty else panel["timestamp_utc"].min().isoformat(),
        "timestamp_max_utc": None if panel.empty else panel["timestamp_utc"].max().isoformat(),
    }
    if zone_weather is not None and zone_wide is not None:
        report["zone_weather_rows"] = int(len(zone_weather))
        report["zone_weather_hours"] = int(len(zone_wide))
        report["panel_rows_with_zone_weather"] = int(panel["timestamp_utc"].isin(zone_wide["timestamp_utc"]).sum())
    if fuel_mix is not None:
        report["fuel_mix_hours"] = int(fuel_mix["timestamp_utc"].nunique())
        report["panel_rows_with_fuel_total"] = int(panel["fuel_total_mwh"].notna().sum())
    return panel, report


def assemble_observed_panel(
    load_dir: Path,
    weather_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
    fuel_mix_dir: Path | None = None,
    zone_weather_dir: Path | None = None,
) -> dict[str, Any]:
    """Join canonical inputs and write a month-partitioned observed panel."""
    load = _read_dataset(load_dir, "canonical load")
    weather = _read_dataset(weather_dir, "regional weather")
    fuel_mix = _read_dataset(fuel_mix_dir, "hourly fuel mix") if fuel_mix_dir is not None else None
    zone_weather = (
        _read_dataset(zone_weather_dir, "zonal weather") if zone_weather_dir is not None else None
    )
    panel, report = assemble_panel(
        load,
        weather,
        fuel_mix=fuel_mix,
        zone_weather=zone_weather,
    )
    if output_dir.exists():
        existing = tuple(output_dir.rglob("*"))
        if existing and not overwrite:
            raise FileExistsError(f"Output directory is not empty: {output_dir}; use --overwrite to replace it")
        if overwrite:
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    periods = panel["timestamp_utc"].dt.strftime("%Y-%m")
    for period, period_frame in panel.groupby(periods, sort=True):
        year, month = period.split("-")
        destination = output_dir / f"year={year}" / f"month={month}" / "panel.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        period_frame.to_parquet(destination, index=False, engine="pyarrow", compression="zstd")
    (output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", type=Path, default=DEFAULT_LOAD)
    parser.add_argument("--weather", type=Path, default=DEFAULT_WEATHER)
    parser.add_argument("--zone-weather", type=Path, default=DEFAULT_ZONE_WEATHER)
    parser.add_argument("--fuel-mix", type=Path, default=DEFAULT_FUEL_MIX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = assemble_observed_panel(
        args.load,
        args.weather,
        args.output,
        overwrite=args.overwrite,
        fuel_mix_dir=args.fuel_mix,
        zone_weather_dir=args.zone_weather,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
