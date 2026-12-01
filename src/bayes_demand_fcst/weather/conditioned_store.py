"""Build the causal Gate 4 conditioned station-hour cube in bounded month windows."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

from bayes_demand_fcst.weather.conditioned import (
    DEFAULT_CLOUD_SPATIAL_LENGTH_M,
    DEFAULT_CONDITIONED_PRIOR_WEIGHT,
    MISSING_PROVENANCE,
    DeltaPressureDrift,
    impute_cloud_fraction,
    impute_visibility,
    reconcile_conditioned_variables,
)
from bayes_demand_fcst.weather.contracts import (
    weather_primary_hourly_schema,
    weather_station_hourly_schema,
)
from bayes_demand_fcst.weather.covariance import SpaceTimeCovariance
from bayes_demand_fcst.weather.primary import align_causal_local
from bayes_demand_fcst.weather.primary_store import (
    _load_clean_window,
    _load_solver_configuration,
    _parse_target_periods,
    _station_geometry,
)
from bayes_demand_fcst.weather.provenance import WeatherProvenance

CONDITIONED_VARIABLES = ("mslp", "vsby", "cloud_frac")
MAX_CONDITIONED_NEIGHBORS = 8
FLOAT_OUTPUT_COLUMNS = tuple(
    field.name
    for field in weather_station_hourly_schema.fields
    if field.logical_type == "float32"
)
PROVENANCE_OUTPUT_COLUMNS = tuple(
    field.name
    for field in weather_station_hourly_schema.fields
    if field.logical_type == "uint8"
)


def _validate_variables(variables: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    selected = tuple(dict.fromkeys(str(variable).strip() for variable in variables))
    if not selected:
        raise ValueError("At least one Gate 4 conditioned variable is required")
    unknown = sorted(set(selected) - set(CONDITIONED_VARIABLES))
    if unknown:
        raise ValueError(f"Unknown conditioned variables: {', '.join(unknown)}")
    return selected


def _discover_primary_partitions(primary_dir: Path) -> dict[str, Path]:
    periods: dict[str, Path] = {}
    for path in sorted(primary_dir.rglob("*.parquet")):
        parts = {part.split("=", 1)[0]: part.split("=", 1)[1] for part in path.parts if "=" in part}
        if "year" not in parts or "month" not in parts:
            continue
        label = f"{parts['year']}-{parts['month']}"
        if label in periods:
            raise ValueError(f"Multiple primary partitions found for {label}")
        periods[label] = path
    if not periods:
        raise FileNotFoundError(f"No primary weather partitions found under {primary_dir}")
    return periods


def _load_primary_period(
    primary_partitions: dict[str, Path],
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> pd.DataFrame:
    period_labels = pd.period_range(period_start.strftime("%Y-%m"), period_end.strftime("%Y-%m"), freq="M")
    missing_periods = [str(period) for period in period_labels if str(period) not in primary_partitions]
    if missing_periods:
        raise FileNotFoundError(f"Missing primary weather partitions: {', '.join(missing_periods)}")
    paths = [primary_partitions[str(period)] for period in period_labels]
    required = set(weather_primary_hourly_schema.required_columns)
    frames = []
    for path in paths:
        frame = pd.read_parquet(path, columns=list(required))
        frame["station_id"] = frame["station_id"].astype(str)
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="raise")
        frames.append(frame)
    output = pd.concat(frames, ignore_index=True)
    output = output.loc[output["timestamp_utc"].between(period_start, period_end)].copy()
    if output.empty:
        raise ValueError(
            f"Primary weather partition has no rows for {period_start.isoformat()} through {period_end.isoformat()}"
        )
    return output


def _partition_label(path: Path) -> str | None:
    parts = {part.split("=", 1)[0]: part.split("=", 1)[1] for part in path.parts if "=" in part}
    if "year" not in parts or "month" not in parts:
        return None
    return f"{parts['year']}-{parts['month']}"


def _fit_delta_pressure_drift_from_artifacts(
    clean_dir: Path,
    primary_dir: Path,
    stations: pd.DataFrame,
    train_end_utc: pd.Timestamp,
) -> DeltaPressureDrift:
    """Fit the fixed-window delta-p drift with one primary read per training month."""
    primary_partitions = _discover_primary_partitions(primary_dir)
    clean_by_period: dict[str, list[Path]] = defaultdict(list)
    for clean_path in sorted(clean_dir.rglob("*.parquet")):
        period_label = _partition_label(clean_path)
        if period_label is not None:
            period_start = pd.Timestamp(pd.Period(period_label, freq="M").start_time, tz="UTC")
            if period_start <= train_end_utc:
                clean_by_period[period_label].append(clean_path)

    elevations = stations.set_index("station_id")["elevation_m"]
    normal_matrix = np.zeros((3, 3), dtype=np.float64)
    normal_vector = np.zeros(3, dtype=np.float64)
    sample_count = 0
    primary_cache: dict[str, pd.DataFrame] = {}

    def load_primary(label: str) -> pd.DataFrame | None:
        path = primary_partitions.get(label)
        if path is None:
            return None
        cached = primary_cache.get(label)
        if cached is None:
            cached = pd.read_parquet(
                path,
                columns=["station_id", "timestamp_utc", "tmpf_12h"],
            )
            cached["station_id"] = cached["station_id"].astype(str)
            cached["timestamp_utc"] = pd.to_datetime(
                cached["timestamp_utc"], utc=True, errors="raise"
            )
            primary_cache[label] = cached
            if len(primary_cache) > 2:
                oldest = sorted(primary_cache)[0]
                del primary_cache[oldest]
        return cached

    for source_period_label, clean_paths in sorted(clean_by_period.items()):
        for clean_path in clean_paths:
            clean = pd.read_parquet(
                clean_path,
                columns=["station_id", "observed_at_utc", "delta_p"],
            )
            clean["station_id"] = clean["station_id"].astype(str)
            clean["observed_at_utc"] = pd.to_datetime(
                clean["observed_at_utc"], utc=True, errors="raise"
            )
            clean = clean.loc[
                clean["observed_at_utc"].le(train_end_utc) & clean["delta_p"].notna()
            ].copy()
            if clean.empty:
                continue
            clean["target_hour"] = clean["observed_at_utc"].dt.ceil("h")
            clean["period"] = clean["target_hour"].dt.strftime("%Y-%m")
            for target_period_label, target_group in clean.groupby("period", sort=True):
                primary = load_primary(str(target_period_label))
                if primary is None:
                    continue
                merged = target_group.merge(
                    primary,
                    left_on=["station_id", "target_hour"],
                    right_on=["station_id", "timestamp_utc"],
                    how="inner",
                    validate="many_to_one",
                )
                if merged.empty:
                    continue
                merged["elevation_m"] = merged["station_id"].map(elevations)
                numeric = merged[["delta_p", "elevation_m", "tmpf_12h"]].apply(
                    pd.to_numeric, errors="coerce"
                )
                finite = np.asarray(
                    np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1),
                    dtype=np.bool_,
                )
                numeric = numeric.loc[finite]
                if numeric.empty:
                    continue
                elevation = numeric["elevation_m"].to_numpy(dtype=np.float64)
                design = np.column_stack(
                    (
                        np.ones(len(numeric), dtype=np.float64),
                        elevation,
                        elevation * (numeric["tmpf_12h"].to_numpy(dtype=np.float64) - 59.0),
                    )
                )
                target = numeric["delta_p"].to_numpy(dtype=np.float64)
                normal_matrix += design.T @ design
                normal_vector += design.T @ target
                sample_count += len(numeric)

    if sample_count < 3:
        raise ValueError("Delta-pressure drift requires at least three causal training samples")
    coefficients, _, rank, _ = np.linalg.lstsq(normal_matrix, normal_vector, rcond=None)
    if rank != 3 or not np.isfinite(coefficients).all():
        raise ValueError("Delta-pressure drift design matrix is rank deficient")
    return DeltaPressureDrift(
        coefficients=(float(coefficients[0]), float(coefficients[1]), float(coefficients[2])),
        sample_count=sample_count,
        design_condition=float(np.linalg.cond(normal_matrix)),
    )


def _initialize_conditioned_frame(
    primary: pd.DataFrame,
    observations: pd.DataFrame,
    variables: tuple[str, ...],
) -> pd.DataFrame:
    raw_variables = tuple("delta_p" if variable == "mslp" else variable for variable in variables)
    frames: list[pd.DataFrame] = []
    for station_id, station_primary in primary.groupby("station_id", sort=True, dropna=False):
        target_hours = pd.DatetimeIndex(station_primary["timestamp_utc"])
        output = station_primary.copy().reset_index(drop=True)
        station_observations = observations.loc[observations["station_id"].eq(station_id)]
        for variable in raw_variables:
            aligned = align_causal_local(station_observations, str(station_id), target_hours, variable)
            output[variable] = aligned[variable].to_numpy(dtype=np.float64)
            output[f"{variable}_provenance"] = aligned[f"{variable}_provenance"].to_numpy(dtype=np.uint8)
            if variable == "delta_p":
                output["delta_p_kriging_variance"] = 0.0
                output.loc[
                    output["delta_p_provenance"].eq(MISSING_PROVENANCE),
                    "delta_p_kriging_variance",
                ] = np.nan
        frames.append(output)
    if not frames:
        raise ValueError("Primary weather input has no station-hour rows")
    return pd.concat(frames, ignore_index=True)


def _neighbor_arrays(
    stations: pd.DataFrame,
    distances: dict[tuple[str, str], float],
    neighbors: dict[str, tuple[str, ...]],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    station_ids = tuple(stations.sort_values("station_id")["station_id"].astype(str))
    positions = {station_id: position for position, station_id in enumerate(station_ids)}
    neighbor_count = max(0, len(station_ids) - 1)
    neighbor_indices = np.full((len(station_ids), neighbor_count), -1, dtype=np.int64)
    neighbor_distances = np.full((len(station_ids), neighbor_count), np.inf, dtype=np.float64)
    for row, station_id in enumerate(station_ids):
        selected = tuple(neighbors[station_id][1 : neighbor_count + 1])
        for column, neighbor_id in enumerate(selected):
            neighbor_indices[row, column] = positions[neighbor_id]
            neighbor_distances[row, column] = distances[(station_id, neighbor_id)]
    return station_ids, neighbor_indices, neighbor_distances


def _prior_shrunk_neighbor_estimates(
    values: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_distances: np.ndarray,
    *,
    prior_value: float,
    spatial_length_m: float,
    prior_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    available = neighbor_indices >= 0
    safe_indices = np.maximum(neighbor_indices, 0)
    neighbor_values = values[safe_indices]
    valid = available & np.isfinite(neighbor_values)
    active_rank = np.cumsum(valid, axis=1)
    valid &= active_rank <= MAX_CONDITIONED_NEIGHBORS
    weights = np.exp(-neighbor_distances / spatial_length_m)
    weights = np.where(valid, weights, 0.0)
    denominator = prior_weight + weights.sum(axis=1)
    estimates = (
        prior_weight * prior_value + np.sum(np.where(valid, weights * neighbor_values, 0.0), axis=1)
    ) / denominator
    return estimates, np.asarray(valid.any(axis=1), dtype=np.bool_), neighbor_values, valid


def _fill_conditioned_variables(
    frame: pd.DataFrame,
    stations: pd.DataFrame,
    distances: dict[tuple[str, str], float],
    neighbors: dict[str, tuple[str, ...]],
    drift: DeltaPressureDrift,
    covariance: dict[str, SpaceTimeCovariance],
    idw_parameters: dict[str, float],
    variables: tuple[str, ...],
) -> pd.DataFrame:
    output = frame.copy()
    raw_variables = tuple("delta_p" if variable == "mslp" else variable for variable in variables)
    station_ids, neighbor_indices, neighbor_distances = _neighbor_arrays(
        stations, distances, neighbors
    )
    elevations = stations.set_index("station_id")["elevation_m"].reindex(station_ids).to_numpy(dtype=np.float64)
    beta_0, beta_1, beta_2 = drift.coefficients

    for _, target_frame in output.groupby("timestamp_utc", sort=True):
        station_frame = target_frame.set_index("station_id").reindex(station_ids)
        row_indices = pd.Series(target_frame.index.to_numpy(), index=target_frame["station_id"].astype(str)).reindex(station_ids)
        row_indices_array = row_indices.to_numpy(dtype=np.int64)

        if "delta_p" in raw_variables:
            delta_p = station_frame["delta_p"].to_numpy(dtype=np.float64)
            tmpf_12h = station_frame["tmpf_12h"].to_numpy(dtype=np.float64)
            priors = beta_0 + beta_1 * elevations + beta_2 * elevations * (tmpf_12h - 59.0)
            residuals = delta_p - priors
            residual_estimates, used_spatial, _, _ = _prior_shrunk_neighbor_estimates(
                residuals,
                neighbor_indices,
                neighbor_distances,
                prior_value=0.0,
                spatial_length_m=covariance["delta_p"].spatial_length_m,
                prior_weight=DEFAULT_CONDITIONED_PRIOR_WEIGHT,
            )
            missing = ~np.isfinite(delta_p)
            if missing.any():
                positions = row_indices_array[missing]
                output.loc[positions, "delta_p"] = priors[missing] + residual_estimates[missing]
                output.loc[positions, "delta_p_kriging_variance"] = covariance["delta_p"].variance
                output.loc[positions, "delta_p_provenance"] = int(WeatherProvenance.SPATIOTEMPORAL_KRIG)
                output.loc[positions, "delta_p_used_spatial"] = used_spatial[missing]

        if "vsby" in raw_variables:
            visibility = station_frame["vsby"].to_numpy(dtype=np.float64)
            transformed, used_spatial, _, _ = _prior_shrunk_neighbor_estimates(
                np.log(visibility + 0.1),
                neighbor_indices,
                neighbor_distances,
                prior_value=math.log(10.1),
                spatial_length_m=idw_parameters["spatial_length_m"],
                prior_weight=idw_parameters["prior_weight"],
            )
            estimates = np.clip(np.exp(transformed) - 0.1, 0.0, 10.0)
            missing = ~np.isfinite(visibility)
            if missing.any():
                positions = row_indices_array[missing]
                output.loc[positions, "vsby"] = estimates[missing]
                output.loc[positions, "vsby_provenance"] = int(WeatherProvenance.SPATIOTEMPORAL_KRIG)
                output.loc[positions, "vsby_used_spatial"] = used_spatial[missing]

        if "cloud_frac" in raw_variables:
            cloud_fraction = station_frame["cloud_frac"].to_numpy(dtype=np.float64)
            estimates, used_spatial, neighbor_values, valid = _prior_shrunk_neighbor_estimates(
                cloud_fraction,
                neighbor_indices,
                neighbor_distances,
                prior_value=0.0,
                spatial_length_m=DEFAULT_CLOUD_SPATIAL_LENGTH_M,
                prior_weight=DEFAULT_CONDITIONED_PRIOR_WEIGHT,
            )
            valid_any = valid.any(axis=1)
            all_clear = valid_any & np.all((neighbor_values == 0.0) | ~valid, axis=1)
            all_overcast = valid_any & np.all((neighbor_values == 1.0) | ~valid, axis=1)
            estimates[all_clear] = 0.0
            estimates[all_overcast] = 1.0
            estimates = np.clip(estimates, 0.0, 1.0)
            missing = ~np.isfinite(cloud_fraction)
            if missing.any():
                positions = row_indices_array[missing]
                output.loc[positions, "cloud_frac"] = estimates[missing]
                output.loc[positions, "cloud_frac_provenance"] = int(WeatherProvenance.SPATIOTEMPORAL_KRIG)
                output.loc[positions, "cloud_frac_used_spatial"] = used_spatial[missing]
    return output


def _validate_conditioned_physics(frame: pd.DataFrame, variables: tuple[str, ...]) -> dict[str, int]:
    quality = {
        "duplicate_station_hours": int(frame.duplicated(["station_id", "timestamp_utc"]).sum()),
        "mslp_out_of_bounds": 0,
        "vsby_out_of_bounds": 0,
        "cloud_frac_out_of_bounds": 0,
        "non_finite_conditioned_values": 0,
    }
    if "mslp" in variables:
        quality["mslp_out_of_bounds"] = int(
            frame["mslp"].lt(965.0).sum() + frame["mslp"].gt(1055.0).sum()
        )
    if "vsby" in variables:
        quality["vsby_out_of_bounds"] = int(
            frame["vsby"].lt(0.0).sum() + frame["vsby"].gt(10.0).sum()
        )
    if "cloud_frac" in variables:
        quality["cloud_frac_out_of_bounds"] = int(
            frame["cloud_frac"].lt(0.0).sum() + frame["cloud_frac"].gt(1.0).sum()
        )
    quality["non_finite_conditioned_values"] = int(
        sum((~np.isfinite(frame[variable].to_numpy(dtype=np.float64))).sum() for variable in variables)
    )
    failures = [f"{key}={value}" for key, value in quality.items() if value]
    if failures:
        raise ValueError(f"Conditioned cube physical validation failed: {', '.join(failures)}")
    return quality


def _accumulate_methods(frame: pd.DataFrame, variables: tuple[str, ...]) -> dict[str, Any]:
    report: dict[str, dict[str, int]] = {}
    for output_variable in variables:
        source_variable = "delta_p" if output_variable == "mslp" else output_variable
        provenance = frame[f"{source_variable}_provenance"]
        used_spatial = frame.get(f"{source_variable}_used_spatial")
        spatial = provenance.eq(int(WeatherProvenance.SPATIOTEMPORAL_KRIG))
        used = used_spatial.fillna(False).astype(bool) if used_spatial is not None else spatial
        report[output_variable] = {
            "local_exact": int(provenance.eq(int(WeatherProvenance.EXACT_ON_HOUR)).sum()),
            "local_temporal": int(provenance.eq(int(WeatherProvenance.LOCAL_TEMPORAL)).sum()),
            "spatial": int((spatial & used).sum()),
            "prior_fallback": int((spatial & ~used).sum()),
        }
    return report


def _cast_station_output(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for field in weather_station_hourly_schema.fields:
        if field.name not in output.columns:
            if field.logical_type == "uint8":
                output[field.name] = MISSING_PROVENANCE
            else:
                output[field.name] = np.nan
    output["station_id"] = output["station_id"].astype("string")
    output["timestamp_utc"] = pd.to_datetime(output["timestamp_utc"], utc=True, errors="raise")
    for column in FLOAT_OUTPUT_COLUMNS:
        output[column] = pd.to_numeric(output[column], errors="coerce").astype("float32")
    for column in PROVENANCE_OUTPUT_COLUMNS:
        output[column] = (
            pd.to_numeric(output[column], errors="coerce")
            .fillna(MISSING_PROVENANCE)
            .astype("uint8")
        )
    return output.loc[:, list(weather_station_hourly_schema.required_columns)]


def build_weather_station_hourly(
    clean_dir: Path,
    primary_dir: Path,
    calibration_dir: Path,
    station_metadata_path: Path,
    output_dir: Path,
    *,
    variables: tuple[str, ...] = CONDITIONED_VARIABLES,
    year_months: tuple[str, ...] | None = None,
    start_utc: datetime | pd.Timestamp | None = None,
    end_utc: datetime | pd.Timestamp | None = None,
    delta_pressure_drift: DeltaPressureDrift | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build the causal Gate 4 conditioned station-hour cube from Gate 1 and Gate 3 artifacts."""
    started_at = time.monotonic()
    selected_variables = _validate_variables(variables)
    periods = _parse_target_periods(year_months, start_utc, end_utc)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory is not empty: {output_dir}; use --overwrite to replace it")

    stations, distances, neighbors = _station_geometry(station_metadata_path)
    train_end, covariance, idw_parameters = _load_solver_configuration(calibration_dir)
    required_covariance = {"delta_p" if variable == "mslp" else variable for variable in selected_variables}
    for variable in required_covariance:
        if variable in {"delta_p", "cloud_frac"} and variable not in covariance:
            raise ValueError(f"Solver configuration has no covariance parameters for {variable}")

    drift = delta_pressure_drift or _fit_delta_pressure_drift_from_artifacts(
        clean_dir,
        primary_dir,
        stations,
        train_end,
    )
    primary_partitions = _discover_primary_partitions(primary_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    rows_written = 0
    periods_processed = 0
    methods: dict[str, dict[str, int]] = {
        variable: {"local_exact": 0, "local_temporal": 0, "spatial": 0, "prior_fallback": 0}
        for variable in selected_variables
    }
    physical_quality: dict[str, int] = {}
    future_observations_excluded = 0
    input_rows_scanned = 0

    try:
        expected_stations = set(stations["station_id"])
        for period, period_start, period_end in periods:
            primary = _load_primary_period(primary_partitions, period_start, period_end)
            actual_stations = set(primary["station_id"])
            if actual_stations != expected_stations:
                missing_stations = sorted(expected_stations - actual_stations)
                unexpected_stations = sorted(actual_stations - expected_stations)
                raise ValueError(
                    "Primary weather station coverage does not match metadata: "
                    f"missing={missing_stations}, unexpected={unexpected_stations}"
                )
            expected_hours = pd.date_range(period_start, period_end, freq="h", tz="UTC")
            actual_hours = pd.DatetimeIndex(primary["timestamp_utc"].drop_duplicates()).sort_values()
            if not expected_hours.equals(actual_hours):
                raise ValueError(f"Primary weather hours are incomplete for {period}")
            if primary.duplicated(["station_id", "timestamp_utc"]).any():
                raise ValueError(f"Primary weather has duplicate station-hours for {period}")
            source_start = period_start - pd.Timedelta(hours=1)
            observations, _, future_count, _ = _load_clean_window(
                clean_dir,
                source_start,
                period_end,
                ("delta_p", "vsby", "cloud_frac"),
            )
            input_rows_scanned += len(observations)
            future_observations_excluded += future_count
            cube = _initialize_conditioned_frame(primary, observations, selected_variables)
            cube = _fill_conditioned_variables(
                cube,
                stations,
                distances,
                neighbors,
                drift,
                covariance,
                idw_parameters,
                selected_variables,
            )
            cube, reconcile_quality = reconcile_conditioned_variables(cube)
            physics = _validate_conditioned_physics(cube, selected_variables)
            for key, value in {**reconcile_quality, **physics}.items():
                physical_quality[key] = physical_quality.get(key, 0) + int(value)
            period_methods = _accumulate_methods(cube, selected_variables)
            for variable in selected_variables:
                for method, count in period_methods[variable].items():
                    methods[variable][method] += count
            cube = _cast_station_output(cube)
            weather_station_hourly_schema.validate_columns(cube.columns)
            destination = staging / f"year={period.year}" / f"month={period.month:02d}" / "station.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            cube.to_parquet(destination, index=False, engine="pyarrow", compression="zstd")
            rows_written += len(cube)
            periods_processed += 1

        report: dict[str, Any] = {
            "schema": {
                "name": weather_station_hourly_schema.name,
                "version": weather_station_hourly_schema.version,
                "primary_key": list(weather_station_hourly_schema.primary_key),
            },
            "accepted": True,
            "train_end_utc": train_end.isoformat(),
            "target_start_utc": periods[0][1].isoformat(),
            "target_end_utc": periods[-1][2].isoformat(),
            "variables": list(selected_variables),
            "periods_processed": periods_processed,
            "input_rows_scanned": input_rows_scanned,
            "row_count_written": rows_written,
            "station_count": int(len(stations)),
            "elapsed_seconds": time.monotonic() - started_at,
            "future_observations_excluded": future_observations_excluded,
            "delta_pressure_drift": {
                "coefficients": list(drift.coefficients),
                "sample_count": drift.sample_count,
                "design_condition": drift.design_condition,
            },
            "methods": methods,
            "quality": physical_quality,
        }
        (staging / "quality_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.rename(output_dir)
        return report
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
