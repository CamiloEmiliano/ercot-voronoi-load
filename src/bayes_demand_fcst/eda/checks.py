"""Allowlisted, bounded read-only follow-up checks for Level 1 EDA."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow.parquet as pq

from .contracts import (
    ArtifactReference,
    CheckRequest,
    CheckResult,
    Finding,
    FindingKind,
    JSONValue,
    SamplingMetadata,
)


ALLOWED_ARTIFACT_PATHS: dict[str, str] = {
    "eda_panel_fixture": "tests/fixtures/eda_panel.parquet",
    "ercot_hourly_panel": "data/processed/ercot_hourly_panel",
    "load_hourly": "data/interim/load_hourly",
}

CheckRunner = Callable[[pd.DataFrame, CheckRequest], Finding]


@dataclass(frozen=True, slots=True)
class CheckParameter:
    name: str
    value_type: type
    required: bool = True
    choices: tuple[Any, ...] = ()
    minimum: int | float | None = None
    maximum: int | float | None = None

    @property
    def type_name(self) -> str:
        names = {int: "integer", float: "number", str: "string", bool: "boolean"}
        return names.get(self.value_type, self.value_type.__name__)


@dataclass(frozen=True, slots=True)
class RegisteredCheck:
    check_id: str
    purpose: str
    parameters: tuple[CheckParameter, ...]
    allowed_artifacts: tuple[str, ...]
    max_files: int
    max_rows: int
    can_support: str
    cannot_support: str
    runner: CheckRunner

    @property
    def parameter_contract(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {
                "name": parameter.name,
                "type": parameter.type_name,
                "required": parameter.required,
                "choices": list(parameter.choices),
                "minimum": parameter.minimum,
                "maximum": parameter.maximum,
            }
            for parameter in self.parameters
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "purpose": self.purpose,
            "parameters": list(self.parameter_contract),
            "allowed_artifacts": list(self.allowed_artifacts),
            "max_files": self.max_files,
            "max_rows": self.max_rows,
            "can_support": self.can_support,
            "cannot_support": self.cannot_support,
        }


def _artifact_files(path: Path) -> tuple[Path, ...]:
    if path.is_file() and path.suffix == ".parquet":
        return (path,)
    if path.is_dir():
        return tuple(sorted(path.rglob("*.parquet")))
    return ()


def _resolve_artifact(project_root: Path, artifact_id: str) -> tuple[Path, tuple[Path, ...]]:
    relative = ALLOWED_ARTIFACT_PATHS.get(artifact_id)
    if relative is None:
        raise ValueError(f"artifact_id {artifact_id!r} is not registered")
    root = project_root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Artifact path {relative!r} escapes project root") from error
    files = _artifact_files(path)
    if not files:
        raise FileNotFoundError(f"No Parquet files found for artifact_id {artifact_id!r}")
    return path, files


def _validate_parameter(parameter: CheckParameter, value: Any) -> None:
    expected = parameter.value_type
    if expected is int:
        valid_type = isinstance(value, int) and not isinstance(value, bool)
    else:
        valid_type = isinstance(value, expected)
    if not valid_type:
        raise ValueError(f"parameter {parameter.name!r} must be {parameter.type_name}")
    if parameter.choices and value not in parameter.choices:
        choices = ", ".join(repr(choice) for choice in parameter.choices)
        raise ValueError(f"parameter {parameter.name!r} must be one of: {choices}")
    if parameter.minimum is not None and value < parameter.minimum:
        raise ValueError(
            f"parameter {parameter.name!r} must be between {parameter.minimum} and {parameter.maximum}"
        )
    if parameter.maximum is not None and value > parameter.maximum:
        raise ValueError(
            f"parameter {parameter.name!r} must be between {parameter.minimum} and {parameter.maximum}"
        )


def _validate_parameters(check: RegisteredCheck, parameters: Mapping[str, Any]) -> None:
    expected = {parameter.name: parameter for parameter in check.parameters}
    unexpected = sorted(set(parameters) - set(expected))
    if unexpected:
        raise ValueError(f"unexpected parameter: {unexpected[0]}")
    for name, parameter in expected.items():
        if name not in parameters:
            if parameter.required:
                raise ValueError(f"missing parameter: {name}")
            continue
        _validate_parameter(parameter, parameters[name])


def _load_bounded(
    path: Path,
    files: tuple[Path, ...],
    artifact_id: str,
    *,
    max_files: int,
    max_rows: int,
) -> tuple[pd.DataFrame, ArtifactReference, SamplingMetadata]:
    selected_files = files[:max_files]
    available_rows = sum(int(pq.ParquetFile(file).metadata.num_rows) for file in files)
    frames: list[pd.DataFrame] = []
    selected_rows = 0
    for file in selected_files:
        remaining = max_rows - selected_rows
        if remaining <= 0:
            break
        frame = pd.read_parquet(file)
        if len(frame) > remaining:
            frame = frame.iloc[:remaining].copy()
        frames.append(frame)
        selected_rows += len(frame)
    if not frames or selected_rows == 0:
        raise ValueError(f"artifact_id {artifact_id!r} yielded no bounded rows")
    sampled = pd.concat(frames, ignore_index=True)
    digest = hashlib.sha256()
    for file in selected_files:
        digest.update(str(file.relative_to(path if path.is_dir() else path.parent)).encode("utf-8"))
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    artifact = ArtifactReference(
        artifact_id=artifact_id,
        path=str(path),
        format="parquet",
        file_count=len(files),
        row_count=available_rows,
        sha256=digest.hexdigest(),
    )
    sampling = SamplingMetadata(
        strategy="ordered_bounded",
        ordering="repository path ascending; source row order preserved",
        seed=0,
        available_rows=available_rows,
        selected_rows=selected_rows,
        selected_files=tuple(str(file) for file in selected_files),
        reason=f"Registry limit of {max_files} files and {max_rows} rows",
    )
    return sampled, artifact, sampling


def _inspect_timestamp_gaps(frame: pd.DataFrame, request: CheckRequest) -> Finding:
    if "timestamp_utc" not in frame.columns:
        raise ValueError("inspect_timestamp_gaps requires timestamp_utc")
    max_gap_value = request.parameters["max_gap_hours"]
    if not isinstance(max_gap_value, int) or isinstance(max_gap_value, bool):
        raise ValueError("max_gap_hours must be integer")
    max_gap_hours = max_gap_value
    parsed = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
    valid = parsed.dropna().drop_duplicates().sort_values().tolist()
    over_max = []
    for previous, current in zip(valid, valid[1:]):
        delta = current - previous
        if delta <= pd.Timedelta(hours=1):
            continue
        gap_hours = float(delta / pd.Timedelta(hours=1))
        over_max.append(
            {
                "previous_timestamp_utc": previous.isoformat(),
                "next_timestamp_utc": current.isoformat(),
                "gap_hours": gap_hours,
                "exceeds_limit": gap_hours > max_gap_hours,
            }
        )
    return Finding.create(
        kind=FindingKind.TIMESTAMP,
        artifact_id=request.artifact_id,
        analysis_id="registered_timestamp_gap_v1",
        summary="Hourly UTC gap intervals observed in the bounded sample.",
        value={
            "max_gap_hours": max_gap_hours,
            "parse_failures": int(parsed.isna().sum()),
            "duplicate_count": int(parsed.dropna().duplicated().sum()),
            "gap_count": len(over_max),
            "gaps": over_max,
            "gaps_over_max": [gap for gap in over_max if gap["exceeds_limit"]],
        },
    )


def _summarize_load_by_hour(frame: pd.DataFrame, request: CheckRequest) -> Finding:
    value_column = str(request.parameters["value_column"])
    required = {"timestamp_utc", value_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"summarize_load_by_hour is missing columns: {', '.join(missing)}")
    work = pd.DataFrame(
        {
            "timestamp_utc": pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce"),
            "value": pd.to_numeric(frame[value_column], errors="coerce"),
        }
    ).dropna()
    grouped = work.groupby(work["timestamp_utc"].dt.hour)["value"]
    summary: dict[str, dict[str, JSONValue]] = {
        str(hour): {
            "count": int(stats["count"]),
            "mean": float(stats["mean"]),
            "median": float(stats["50%"]),
            "min": float(stats["min"]),
            "max": float(stats["max"]),
        }
        for hour, stats in grouped.describe().iterrows()
    }
    return Finding.create(
        kind=FindingKind.SEASONALITY,
        artifact_id=request.artifact_id,
        analysis_id="registered_load_hour_v1",
        summary="Bounded UTC hour-of-day summary for the registered load value column.",
        value={
            "value_column": value_column,
            "hourly_summary": cast(dict[str, JSONValue], summary),
        },
    )


def _summarize_temperature_bands(frame: pd.DataFrame, request: CheckRequest) -> Finding:
    value_column_value = request.parameters["value_column"]
    if not isinstance(value_column_value, str):
        raise ValueError("value_column must be string")
    value_column = value_column_value
    band_width_value = request.parameters["band_width_f"]
    if not isinstance(band_width_value, int) or isinstance(band_width_value, bool):
        raise ValueError("band_width_f must be integer")
    band_width = band_width_value
    if value_column not in frame.columns:
        raise ValueError(f"summarize_temperature_bands is missing column: {value_column}")
    values = pd.to_numeric(frame[value_column], errors="coerce").astype("float64")
    finite = values[values.ne(float("-inf")) & values.ne(float("inf"))].dropna()
    bands = (finite // band_width) * band_width
    summary = []
    for lower_bound, grouped in finite.groupby(bands):
        summary.append(
            {
                "lower_bound": int(lower_bound),
                "upper_bound_exclusive": int(lower_bound + band_width),
                "count": int(grouped.size),
                "mean": float(grouped.mean()),
            }
        )
    return Finding.create(
        kind=FindingKind.DISTRIBUTION,
        artifact_id=request.artifact_id,
        analysis_id="registered_temperature_band_v1",
        summary="Bounded fixed-width temperature bands using only approved temperature columns.",
        value={
            "value_column": value_column,
            "band_width": band_width,
            "finite_count": int(finite.size),
            "bands": summary,
        },
    )


REGISTERED_CHECKS: tuple[RegisteredCheck, ...] = (
    RegisteredCheck(
        check_id="inspect_timestamp_gaps",
        purpose="Inspect duplicate, parse, and hourly-gap behavior on a bounded sample.",
        parameters=(CheckParameter("max_gap_hours", int, minimum=1, maximum=168),),
        allowed_artifacts=("eda_panel_fixture", "ercot_hourly_panel", "load_hourly"),
        max_files=12,
        max_rows=100_000,
        can_support="Descriptive evidence about timestamp gaps in the selected bounded sample.",
        cannot_support="Claims about unselected files or the cause of timestamp defects.",
        runner=_inspect_timestamp_gaps,
    ),
    RegisteredCheck(
        check_id="summarize_load_by_hour",
        purpose="Summarize the approved load column by UTC hour.",
        parameters=(CheckParameter("value_column", str, choices=("load_mw",)),),
        allowed_artifacts=("eda_panel_fixture", "ercot_hourly_panel"),
        max_files=12,
        max_rows=100_000,
        can_support="Descriptive hour-of-day load patterns for the selected sample.",
        cannot_support="Forecast selection, causal attribution, or extrapolation beyond the sample.",
        runner=_summarize_load_by_hour,
    ),
    RegisteredCheck(
        check_id="summarize_temperature_bands",
        purpose="Summarize an approved temperature column in fixed Fahrenheit bands.",
        parameters=(
            CheckParameter(
                "value_column",
                str,
                choices=(
                    "tmpf_regional",
                    "tmpf_coast",
                    "tmpf_east",
                    "tmpf_fwest",
                    "tmpf_north",
                    "tmpf_ncent",
                    "tmpf_south",
                    "tmpf_scent",
                    "tmpf_west",
                ),
            ),
            CheckParameter("band_width_f", int, minimum=1, maximum=20),
        ),
        allowed_artifacts=("eda_panel_fixture", "ercot_hourly_panel"),
        max_files=12,
        max_rows=100_000,
        can_support="Descriptive temperature-band counts for the selected sample.",
        cannot_support="Physical causality, comfort thresholds, or load-response effects.",
        runner=_summarize_temperature_bands,
    ),
)


def list_registered_checks() -> tuple[RegisteredCheck, ...]:
    """Return the immutable catalog exposed to human and agent callers."""
    return REGISTERED_CHECKS


def validate_registered_request(request: CheckRequest) -> RegisteredCheck:
    """Validate a proposed check without resolving or reading an artifact."""
    by_id = {check.check_id: check for check in REGISTERED_CHECKS}
    check = by_id.get(request.check_id)
    if check is None:
        raise ValueError(f"unknown check_id: {request.check_id}")
    if request.artifact_id not in check.allowed_artifacts:
        raise ValueError(
            f"artifact_id {request.artifact_id!r} is not allowed for check {request.check_id!r}"
        )
    _validate_parameters(check, request.parameters)
    return check


def execute_registered_check(
    request: CheckRequest,
    *,
    project_root: Path,
    max_files: int | None = None,
    max_rows: int | None = None,
) -> CheckResult:
    """Validate and execute one allowlisted check with optional tighter bounds."""
    check = validate_registered_request(request)
    resolved_max_files = check.max_files if max_files is None else max_files
    resolved_max_rows = check.max_rows if max_rows is None else max_rows
    if not isinstance(resolved_max_files, int) or isinstance(resolved_max_files, bool):
        raise ValueError("max_files must be an integer")
    if not isinstance(resolved_max_rows, int) or isinstance(resolved_max_rows, bool):
        raise ValueError("max_rows must be an integer")
    if resolved_max_files < 1 or resolved_max_files > check.max_files:
        raise ValueError("max_files must be positive and cannot exceed the registry limit")
    if resolved_max_rows < 1 or resolved_max_rows > check.max_rows:
        raise ValueError("max_rows must be positive and cannot exceed the registry limit")
    path, files = _resolve_artifact(project_root, request.artifact_id)
    frame, artifact, sampling = _load_bounded(
        path,
        files,
        request.artifact_id,
        max_files=resolved_max_files,
        max_rows=resolved_max_rows,
    )
    finding = check.runner(frame, request)
    return CheckResult(
        check_id=check.check_id,
        artifact=artifact,
        sampling=sampling,
        finding=finding,
        can_support=check.can_support,
        cannot_support=check.cannot_support,
    )
