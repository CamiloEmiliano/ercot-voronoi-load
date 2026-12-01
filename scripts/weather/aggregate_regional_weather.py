"""Aggregate station-hour weather using clipped Voronoi area weights."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEATHER = PROJECT_ROOT / "data/interim/weather_station_hourly_v0"
DEFAULT_WEIGHTS = PROJECT_ROOT / "data/interim/voronoi_weights/voronoi_weights.parquet"
DEFAULT_ZONE_WEIGHTS = PROJECT_ROOT / "data/interim/voronoi_weights/voronoi_weights_by_zone.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/interim/weather_regional_hourly_v0"
DEFAULT_ZONE_OUTPUT = PROJECT_ROOT / "data/interim/weather_zone_hourly_v0"
LEGACY_WEATHER_VARIABLES = ("tmpf", "dwpf", "relh", "feel", "p01i", "mslp", "alti", "vsby")
WEATHER_VARIABLES = (*LEGACY_WEATHER_VARIABLES, "cloud_frac")
SPATIOTEMPORAL_PROVENANCE = 3


def weather_partitions(weather_dir: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in weather_dir.glob("year=*/month=*" ) if path.is_dir()))


def _add_pressure_tendency(
    result: pd.DataFrame,
    previous_mslp: pd.Series | None = None,
) -> pd.DataFrame:
    current = result.set_index("timestamp_utc")["mslp_regional"] if "timestamp_utc" in result else result["mslp_regional"]
    reference = current if previous_mslp is None else pd.concat((previous_mslp, current))
    lagged = reference.copy()
    lagged.index = lagged.index + pd.Timedelta(hours=3)
    timestamps = current.index.to_series()
    result["mslp_tendency_3h"] = (
        result["mslp_regional"] - timestamps.map(lagged).to_numpy()
    )
    return result


def _weight_station_map(weights: pd.DataFrame) -> pd.DataFrame:
    required = {"station_id", "station_aliases", "area_weight"}
    missing = sorted(required - set(weights.columns))
    if missing:
        raise ValueError(f"Voronoi weights are missing columns: {', '.join(missing)}")
    rows: list[dict[str, Any]] = []
    for row in weights.itertuples(index=False):
        aliases = str(row.station_aliases).split(",")
        for station_id in aliases:
            rows.append(
                {
                    "station_id": station_id,
                    "canonical_station_id": row.station_id,
                    "area_weight": float(row.area_weight),
                }
            )
    mapping = pd.DataFrame(rows)
    if mapping["station_id"].duplicated().any():
        raise ValueError("Voronoi station aliases map one station ID to multiple cells")
    return mapping


def aggregate_weather_frame(
    frame: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    scope: str | None = None,
    variables: tuple[str, ...] = WEATHER_VARIABLES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute weighted values, coverage, and provenance for one spatial scope."""
    required = {"station_id", "timestamp_utc", *variables}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Station weather frame is missing columns: {', '.join(missing)}")
    weight_scopes = {str(value) for value in weights.get("scope", pd.Series(dtype="str")).dropna()}
    if len(weight_scopes) > 1:
        raise ValueError("aggregate_weather_frame requires weights from exactly one scope")
    inferred_scope = next(iter(weight_scopes), None)
    if scope is None:
        scope = inferred_scope or "ercot"
    elif inferred_scope is not None and inferred_scope != scope:
        raise ValueError(f"Requested scope {scope!r} does not match weight scope {inferred_scope!r}")
    if abs(float(weights["area_weight"].sum()) - 1.0) > 1e-9:
        raise ValueError(f"Voronoi weights for {scope} do not sum to one")
    mapping = _weight_station_map(weights)
    if scope != "ercot":
        frame = frame.loc[frame["station_id"].astype(str).isin(set(mapping["station_id"]))].copy()
        if frame.empty:
            raise ValueError(f"No station weather rows map to scope {scope}")
    joined = frame.merge(mapping, on="station_id", how="left", validate="many_to_one")
    if joined["area_weight"].isna().any():
        missing_stations = sorted(joined.loc[joined["area_weight"].isna(), "station_id"].astype(str).unique())[:10]
        raise ValueError(f"Station weather has no Voronoi weight: {missing_stations}")

    timestamp = pd.to_datetime(joined["timestamp_utc"], utc=True, errors="raise")
    joined["timestamp_utc"] = timestamp
    grouped = joined.groupby("timestamp_utc", sort=True)
    result = pd.DataFrame(index=grouped.size().index)
    result.index.name = "timestamp_utc"
    for variable in variables:
        values = pd.to_numeric(joined[variable], errors="coerce")
        cell_input = joined.assign(
            _value=values,
            _valid=values.notna() & joined["area_weight"].gt(0),
        )
        if f"{variable}_provenance" in joined.columns:
            cell_input["_spatial"] = (
                joined[f"{variable}_provenance"].eq(SPATIOTEMPORAL_PROVENANCE)
                & cell_input["_valid"]
            )
        grouping = ["timestamp_utc", "canonical_station_id"]
        aggregate_names = {
            "_cell_value": ("_value", "mean"),
            "_cell_valid": ("_valid", "any"),
            "area_weight": ("area_weight", "first"),
        }
        if "_spatial" in cell_input.columns:
            aggregate_names["_spatial_fraction"] = ("_spatial", "mean")
        cells = cell_input.groupby(grouping, sort=True).agg(**aggregate_names)
        valid_cells = cells["_cell_valid"] & cells["area_weight"].gt(0)
        numerator = (cells["_cell_value"].where(valid_cells, 0.0) * cells["area_weight"].where(valid_cells, 0.0)).groupby(
            level="timestamp_utc", sort=True
        ).sum()
        denominator = cells["area_weight"].where(valid_cells, 0.0).groupby(
            level="timestamp_utc", sort=True
        ).sum()
        result[f"{variable}_regional"] = numerator.div(denominator.where(denominator.gt(0)))
        result[f"{variable}_coverage"] = denominator
        if "_spatial_fraction" in cells.columns:
            spatial_weight = (
                cells["_spatial_fraction"].where(valid_cells, 0.0) * cells["area_weight"].where(valid_cells, 0.0)
            ).groupby(level="timestamp_utc", sort=True).sum()
            result[f"{variable}_spatial_provenance_fraction"] = spatial_weight.div(
                denominator.where(denominator.gt(0))
            )

    result = _add_pressure_tendency(result)

    positive = joined["area_weight"].gt(0)
    contributing = joined["area_weight"].where(positive & joined[list(variables)].notna().any(axis=1))
    result["active_station_count"] = contributing.groupby(joined["timestamp_utc"], sort=True).count()
    result["weather_coverage"] = result[[f"{variable}_coverage" for variable in variables]].mean(axis=1)
    result["configuration_id"] = str(weights["configuration_id"].iloc[0]) if "configuration_id" in weights else "unknown"
    result["scope"] = scope
    result = result.reset_index()
    return result, {
        "scope": scope,
        "station_rows_read": int(len(frame)),
        "regional_rows_written": int(len(result)),
        "timestamps_with_zero_weather_coverage": int(result["weather_coverage"].eq(0).sum()),
    }


def _prepare_output(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        existing = tuple(output_dir.rglob("*"))
        if existing and not overwrite:
            raise FileExistsError(f"Output directory is not empty: {output_dir}; use --overwrite to replace it")
        if overwrite:
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def _aggregate_scope_directory(
    weather_dir: Path,
    weights: pd.DataFrame,
    output_dir: Path,
    *,
    scope: str,
    filename: str,
    relative_prefix: Path | None = None,
    variables: tuple[str, ...] = WEATHER_VARIABLES,
) -> dict[str, Any]:
    partitions = weather_partitions(weather_dir)
    if not partitions:
        raise FileNotFoundError(f"No weather partitions found under {weather_dir}")
    report: dict[str, Any] = {
        "scope": scope,
        "partitions_processed": 0,
        "station_rows_read": 0,
        "regional_rows_written": 0,
        "partitions": {},
    }
    previous_mslp: pd.Series | None = None
    for partition in partitions:
        files = sorted(partition.glob("*.parquet"))
        if not files:
            continue
        frame = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)
        regional, partition_report = aggregate_weather_frame(
            frame,
            weights,
            scope=scope,
            variables=variables,
        )
        regional = _add_pressure_tendency(regional, previous_mslp)
        current_mslp = regional.set_index("timestamp_utc")["mslp_regional"]
        previous_mslp = pd.concat((previous_mslp, current_mslp)) if previous_mslp is not None else current_mslp
        previous_mslp = previous_mslp.sort_index().tail(3)
        relative = partition.relative_to(weather_dir)
        destination = output_dir / (relative_prefix or Path()) / relative / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        regional.to_parquet(destination, index=False, engine="pyarrow", compression="zstd")
        key = str(relative)
        report["partitions"][key] = partition_report
        report["partitions_processed"] += 1
        report["station_rows_read"] += partition_report["station_rows_read"]
        report["regional_rows_written"] += partition_report["regional_rows_written"]
    return report


def aggregate_regional_weather(
    weather_dir: Path,
    weights_path: Path,
    output_dir: Path,
    overwrite: bool = False,
    variables: tuple[str, ...] = WEATHER_VARIABLES,
) -> dict[str, Any]:
    """Aggregate Gate 4 station weather into the statewide regional product."""
    _prepare_output(output_dir, overwrite)
    weights = pd.read_parquet(weights_path)
    report = _aggregate_scope_directory(
        weather_dir,
        weights,
        output_dir,
        scope="ercot",
        filename="regional.parquet",
        variables=variables,
    )
    (output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def aggregate_zonal_weather(
    weather_dir: Path,
    weights_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Aggregate Gate 4 station weather independently for all available weather zones."""
    _prepare_output(output_dir, overwrite)
    weights = pd.read_parquet(weights_path)
    if "scope" not in weights.columns:
        raise ValueError("Zonal Voronoi weights are missing the scope column")
    reports: dict[str, Any] = {}
    scopes = sorted(str(scope) for scope in weights["scope"].dropna().unique())
    for scope in scopes:
        scope_weights = weights.loc[weights["scope"].astype(str).eq(scope)]
        reports[scope] = _aggregate_scope_directory(
            weather_dir,
            scope_weights,
            output_dir,
            scope=scope,
            filename="zone.parquet",
            relative_prefix=Path(f"scope={scope}"),
        )
    report = {"scopes": scopes, "scope_reports": reports}
    (output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", type=Path, default=DEFAULT_WEATHER)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--zone-weights", type=Path, default=DEFAULT_ZONE_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--zone-output", type=Path, default=DEFAULT_ZONE_OUTPUT)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    regional_report = aggregate_regional_weather(
        args.weather,
        args.weights,
        args.output,
        overwrite=args.overwrite,
        variables=LEGACY_WEATHER_VARIABLES if args.legacy else WEATHER_VARIABLES,
    )
    if args.legacy:
        print(json.dumps({"regional": regional_report}, indent=2))
        return
    zonal_report = aggregate_zonal_weather(
        args.weather,
        args.zone_weights,
        args.zone_output,
        overwrite=args.overwrite,
    )
    print(json.dumps({"regional": regional_report, "zonal": zonal_report}, indent=2))


if __name__ == "__main__":
    main()
