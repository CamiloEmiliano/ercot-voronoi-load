from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bayes_demand_fcst.mcp_core.artifact_inspection import (
    ArtifactInspectionError,
    inspect_parquet_artifact,
)
from bayes_demand_fcst.mcp_core.paths import ProjectBoundary


def _write_parquet(path: Path, rows: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"timestamp_utc": [1] * rows, "load_mw": [10.0] * rows}),
        path,
    )


def test_artifact_inspection_reads_only_bounded_parquet_metadata(tmp_path: Path) -> None:
    project = tmp_path / "project"
    artifact = project / "data" / "processed" / "panel.parquet"
    _write_parquet(artifact, rows=3)
    boundary = ProjectBoundary(project)

    value, warnings = inspect_parquet_artifact(
        "ercot_hourly_panel",
        artifact,
        boundary=boundary,
        relative_path="data/processed/panel.parquet",
    )

    assert value == {
        "artifact_id": "ercot_hourly_panel",
        "relative_path": "data/processed/panel.parquet",
        "exists": True,
        "artifact_kind": "file",
        "format": "parquet",
        "selected_file_count": 1,
        "metadata_row_count": 3,
        "selected_bytes": artifact.stat().st_size,
        "inventory": [artifact.name],
        "schema": [
            {"name": "timestamp_utc", "logical_type": "int64"},
            {"name": "load_mw", "logical_type": "double"},
        ],
        "metadata_complete": True,
    }
    assert warnings == ()


def test_artifact_inspection_caps_directory_inventory(tmp_path: Path) -> None:
    project = tmp_path / "project"
    artifact = project / "data" / "processed" / "panel"
    for index in range(3):
        _write_parquet(artifact / f"part-{index}.parquet", rows=index + 1)

    value, warnings = inspect_parquet_artifact(
        "ercot_hourly_panel",
        artifact,
        boundary=ProjectBoundary(project),
        relative_path="data/processed/panel",
        max_files=2,
    )

    assert value["selected_file_count"] == 2
    assert value["metadata_row_count"] == 3
    assert value["metadata_complete"] is False
    assert warnings == ("Only the first 2 Parquet files were included.",)


def test_artifact_inspection_rejects_missing_unsupported_and_escaped_paths(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    boundary = ProjectBoundary(project)

    with pytest.raises(FileNotFoundError):
        inspect_parquet_artifact(
            "missing",
            project / "missing.parquet",
            boundary=boundary,
            relative_path="missing.parquet",
        )

    unsupported = project / "artifact.csv"
    unsupported.write_text("x\n", encoding="utf-8")
    with pytest.raises(ArtifactInspectionError, match="unsupported"):
        inspect_parquet_artifact(
            "unsupported",
            unsupported,
            boundary=boundary,
            relative_path="artifact.csv",
        )

    outside = tmp_path / "outside.parquet"
    _write_parquet(outside)
    (project / "escape.parquet").symlink_to(outside)
    with pytest.raises(Exception, match="escapes"):
        inspect_parquet_artifact(
            "escape",
            project / "escape.parquet",
            boundary=boundary,
            relative_path="escape.parquet",
        )
