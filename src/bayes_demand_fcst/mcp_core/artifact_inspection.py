"""Bounded metadata inspection for registered Parquet artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pyarrow.parquet as pq

from bayes_demand_fcst.eda.contracts import JSONValue

from .paths import ProjectBoundary

DEFAULT_MAX_ARTIFACT_FILES: Final = 100
MAX_SCHEMA_FIELDS: Final = 200


class ArtifactInspectionError(ValueError):
    """Raised when a registered artifact is not a supported Parquet target."""


def inspect_parquet_artifact(
    artifact_id: str,
    path: Path,
    *,
    boundary: ProjectBoundary,
    relative_path: str,
    max_files: int = DEFAULT_MAX_ARTIFACT_FILES,
) -> tuple[dict[str, JSONValue], tuple[str, ...]]:
    """Return bounded Parquet metadata without loading row values."""
    if max_files < 1:
        raise ValueError("max_files must be positive")
    safe_path = boundary.resolve_existing_path(path)
    if not safe_path.exists():
        raise FileNotFoundError("The registered artifact is unavailable.")

    if safe_path.is_file():
        if safe_path.suffix.lower() != ".parquet":
            raise ArtifactInspectionError("The registered artifact file is unsupported.")
        candidates = (safe_path,)
        artifact_kind = "file"
        truncated = False
    elif safe_path.is_dir():
        discovered = []
        truncated = False
        for candidate in sorted(safe_path.rglob("*.parquet")):
            discovered.append(boundary.resolve_existing_path(candidate))
            if len(discovered) > max_files:
                truncated = True
                break
        candidates = tuple(discovered[:max_files])
        artifact_kind = "directory"
    else:
        raise ArtifactInspectionError("The registered artifact path is unsupported.")

    if not candidates:
        raise ArtifactInspectionError("The registered artifact has no Parquet files.")

    inventory: list[str] = []
    row_count = 0
    byte_count = 0
    schema_fields: list[JSONValue] | None = None
    warnings: list[str] = []
    for candidate in candidates:
        try:
            parquet = pq.ParquetFile(candidate)
            metadata = parquet.metadata
            if schema_fields is None:
                schema_fields = [
                    {"name": field.name, "logical_type": str(field.type)}
                    for field in parquet.schema_arrow
                ]
            row_count += int(metadata.num_rows)
            byte_count += candidate.stat().st_size
        except (OSError, ValueError) as error:
            raise ArtifactInspectionError("The registered Parquet metadata is invalid.") from error
        if artifact_kind == "file":
            inventory.append(candidate.name)
        else:
            try:
                inventory.append(str(candidate.relative_to(safe_path)))
            except ValueError:
                inventory.append(candidate.name)

    if schema_fields is not None and len(schema_fields) > MAX_SCHEMA_FIELDS:
        schema_fields = schema_fields[:MAX_SCHEMA_FIELDS]
        warnings.append(
            f"Only the first {MAX_SCHEMA_FIELDS} schema fields were included."
        )
    if truncated:
        warnings.append(f"Only the first {max_files} Parquet files were included.")

    value: dict[str, JSONValue] = {
        "artifact_id": artifact_id,
        "relative_path": relative_path,
        "exists": True,
        "artifact_kind": artifact_kind,
        "format": "parquet",
        "selected_file_count": len(candidates),
        "metadata_row_count": row_count,
        "selected_bytes": byte_count,
        "inventory": inventory,
        "schema": schema_fields if schema_fields is not None else [],
        "metadata_complete": not truncated,
    }
    return value, tuple(warnings)
