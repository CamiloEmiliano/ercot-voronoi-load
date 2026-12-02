"""Deterministic, read-only profiling for Level 1 EDA evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from .contracts import (
    ArtifactReference,
    Finding,
    FindingKind,
    ProfileBundle,
    SamplingMetadata,
)


CORRELATION_WARNING = "Correlation does not imply causation."


def _optional_float(value: Any) -> float | None:
    number = float(value)
    if pd.isna(number):
        return None
    return number


def _make_finding(
    *,
    kind: FindingKind,
    artifact_id: str,
    analysis_id: str,
    summary: str,
    value: dict[str, Any],
) -> Finding:
    return Finding.create(
        kind=kind,
        artifact_id=artifact_id,
        analysis_id=analysis_id,
        summary=summary,
        value=value,
    )


def _schema_finding(frame: pd.DataFrame, artifact_id: str) -> Finding:
    return _make_finding(
        kind=FindingKind.SCHEMA,
        artifact_id=artifact_id,
        analysis_id="schema_v1",
        summary="Schema, row count, and pandas dtypes for the analyzed frame.",
        value={
            "row_count": len(frame),
            "column_count": len(frame.columns),
            "columns": [str(column) for column in frame.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        },
    )


def _timestamp_finding(frame: pd.DataFrame, artifact_id: str) -> Finding | None:
    if "timestamp_utc" not in frame.columns:
        return None
    parsed = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
    valid = parsed.dropna().sort_values()
    deltas = valid.drop_duplicates().diff().dropna()
    cadence = pd.Timedelta(hours=1)
    gap_deltas = deltas[deltas > cadence]
    return _make_finding(
        kind=FindingKind.TIMESTAMP,
        artifact_id=artifact_id,
        analysis_id="timestamp_v1",
        summary="UTC parseability, order, duplicates, range, and hourly gaps.",
        value={
            "row_count": len(frame),
            "parseable_count": int(parsed.notna().sum()),
            "parse_failures": int(parsed.isna().sum()),
            "min": None if valid.empty else valid.min().isoformat(),
            "max": None if valid.empty else valid.max().isoformat(),
            "duplicate_count": int(parsed.dropna().duplicated().sum()),
            "monotonic": bool(parsed.is_monotonic_increasing),
            "gap_count": int(len(gap_deltas)),
            "missing_hour_count": int(
                sum(max(int(delta / cadence) - 1, 0) for delta in gap_deltas)
            ),
        },
    )


def _missingness_finding(frame: pd.DataFrame, artifact_id: str) -> Finding:
    by_period: dict[str, dict[str, Any]] = {}
    if "timestamp_utc" in frame.columns:
        timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
        valid = timestamps.notna()
        for period, indices in frame.loc[valid].groupby(timestamps.loc[valid].dt.strftime("%Y-%m")).groups.items():
            grouped = frame.loc[indices]
            missing = {
                str(column): float(grouped[column].isna().mean())
                for column in grouped.columns
                if grouped[column].isna().any()
            }
            by_period[str(period)] = {
                "row_count": int(len(grouped)),
                "columns_with_missing": missing,
            }
    return _make_finding(
        kind=FindingKind.MISSINGNESS,
        artifact_id=artifact_id,
        analysis_id="missingness_v1",
        summary="Missing counts and fractions by column and UTC month.",
        value={
            "by_column": {
                str(column): (float(frame[column].isna().mean()) if len(frame) else 0.0)
                for column in frame.columns
            },
            "counts": {str(column): int(frame[column].isna().sum()) for column in frame.columns},
            "by_utc_month": by_period,
        },
    )


def _distribution_finding(frame: pd.DataFrame, artifact_id: str) -> Finding:
    numeric = frame.select_dtypes(include="number")
    columns: dict[str, dict[str, float | int | None]] = {}
    for column in numeric.columns:
        values = pd.to_numeric(numeric[column], errors="coerce").dropna()
        finite = values[values.map(lambda item: float("-inf") < float(item) < float("inf"))]
        if finite.empty:
            columns[str(column)] = {
                "count": 0,
                "min": None,
                "p01": None,
                "p05": None,
                "median": None,
                "mean": None,
                "std": None,
                "p95": None,
                "p99": None,
                "max": None,
            }
            continue
        columns[str(column)] = {
            "count": int(finite.size),
            "min": float(finite.min()),
            "p01": float(finite.quantile(0.01)),
            "p05": float(finite.quantile(0.05)),
            "median": float(finite.median()),
            "mean": float(finite.mean()),
            "std": _optional_float(finite.std()),
            "p95": float(finite.quantile(0.95)),
            "p99": float(finite.quantile(0.99)),
            "max": float(finite.max()),
        }
    return _make_finding(
        kind=FindingKind.DISTRIBUTION,
        artifact_id=artifact_id,
        analysis_id="distribution_v1",
        summary="Finite numeric distributions with central and tail quantiles.",
        value={"columns": columns},
    )


def _seasonality_finding(frame: pd.DataFrame, artifact_id: str) -> Finding:
    hourly_means: dict[str, float] = {}
    monthly_means: dict[str, float] = {}
    if {"timestamp_utc", "load_mw"}.issubset(frame.columns):
        work = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce"),
                "load_mw": pd.to_numeric(frame["load_mw"], errors="coerce"),
            }
        ).dropna()
        if not work.empty:
            hourly = work.groupby(work["timestamp_utc"].dt.hour)["load_mw"].mean()
            monthly = work.groupby(work["timestamp_utc"].dt.strftime("%Y-%m"))["load_mw"].mean()
            hourly_means = {str(int(hour)): float(mean) for hour, mean in hourly.items()}
            monthly_means = {str(period): float(mean) for period, mean in monthly.items()}
    return _make_finding(
        kind=FindingKind.SEASONALITY,
        artifact_id=artifact_id,
        analysis_id="seasonality_v1",
        summary="UTC hourly and monthly load means for compact descriptive seasonality checks.",
        value={
            "hourly_load_mean": hourly_means,
            "hourly_load_mean_rows": len(hourly_means),
            "monthly_load_mean": monthly_means,
        },
    )


def _correlation_finding(frame: pd.DataFrame, artifact_id: str) -> Finding:
    numeric = frame.select_dtypes(include="number")
    correlations: dict[str, float] = {}
    if "load_mw" in numeric.columns:
        matrix = numeric.corr(numeric_only=True)
        if "load_mw" in matrix.columns:
            series = matrix["load_mw"].drop(labels=["load_mw"], errors="ignore").dropna()
            ordered = series.abs().sort_values(ascending=False, kind="mergesort").index
            correlations = {
                str(column): float(series[column]) for column in list(ordered)[:20]
            }
    return _make_finding(
        kind=FindingKind.CORRELATION,
        artifact_id=artifact_id,
        analysis_id="correlation_v1",
        summary="Pearson correlations with load, bounded to the strongest twenty numeric fields.",
        value={"warning": CORRELATION_WARNING, "load_correlations": correlations},
    )


def _provenance_finding(frame: pd.DataFrame, artifact_id: str) -> Finding:
    weather_coverage: dict[str, dict[str, float | int | None]] = {}
    provenance_counts: dict[str, dict[str, int]] = {}
    for column in frame.columns:
        name = str(column)
        if name == "weather_coverage" or name.endswith("_coverage"):
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            weather_coverage[name] = {
                "count": int(values.size),
                "min": None if values.empty else float(values.min()),
                "mean": None if values.empty else float(values.mean()),
                "max": None if values.empty else float(values.max()),
            }
        if name.endswith("_provenance"):
            counts = frame[column].value_counts(dropna=True).sort_index()
            provenance_counts[name] = {
                str(value): int(count) for value, count in counts.items()
            }
    return _make_finding(
        kind=FindingKind.PROVENANCE,
        artifact_id=artifact_id,
        analysis_id="provenance_v1",
        summary="Weather coverage bounds and station provenance-method counts when present.",
        value={"coverage": weather_coverage, "provenance_counts": provenance_counts},
    )


def profile_frame(frame: pd.DataFrame, *, artifact_id: str) -> tuple[Finding, ...]:
    """Produce deterministic findings without mutating the source dataframe."""
    findings = [
        _schema_finding(frame, artifact_id),
    ]
    timestamp = _timestamp_finding(frame, artifact_id)
    if timestamp is not None:
        findings.append(timestamp)
    findings.extend(
        (
            _missingness_finding(frame, artifact_id),
            _distribution_finding(frame, artifact_id),
            _seasonality_finding(frame, artifact_id),
            _correlation_finding(frame, artifact_id),
            _provenance_finding(frame, artifact_id),
        )
    )
    return tuple(findings)


def _artifact_files(path: Path) -> tuple[Path, ...]:
    if path.is_file() and path.suffix == ".parquet":
        return (path,)
    if path.is_dir():
        return tuple(sorted(path.rglob("*.parquet")))
    return ()


def _sha256_files(files: tuple[Path, ...], root: Path | None) -> str:
    digest = hashlib.sha256()
    for file in files:
        name = file.name if root is None else str(file.relative_to(root))
        digest.update(name.encode("utf-8"))
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def profile_parquet_artifact(
    path: Path,
    *,
    artifact_id: str,
    max_files: int | None = None,
) -> ProfileBundle:
    """Profile a Parquet file or directory with explicit file and row inventory."""
    if max_files is not None and max_files < 1:
        raise ValueError("max_files must be positive when provided")
    files = _artifact_files(path)
    if not files:
        raise FileNotFoundError(f"No Parquet files found under {path}")
    selected_files = files if max_files is None else files[:max_files]
    available_rows = sum(int(pq.ParquetFile(file).metadata.num_rows) for file in files)
    frame = pd.concat((pd.read_parquet(file) for file in selected_files), ignore_index=True)
    root = path if path.is_dir() else None
    artifact = ArtifactReference(
        artifact_id=artifact_id,
        path=str(path),
        format="parquet",
        file_count=len(files),
        row_count=available_rows,
        sha256=_sha256_files(files, root),
    )
    sampling = SamplingMetadata(
        strategy="ordered_files",
        ordering="repository path ascending; source row order preserved",
        seed=0,
        available_rows=available_rows,
        selected_rows=len(frame),
        selected_files=tuple(str(file) for file in selected_files),
        reason=(
            "All available Parquet files"
            if max_files is None or len(selected_files) == len(files)
            else f"First {max_files} files for bounded EDA"
        ),
    )
    return ProfileBundle(
        artifact=artifact,
        sampling=sampling,
        findings=profile_frame(frame, artifact_id=artifact_id),
    )
