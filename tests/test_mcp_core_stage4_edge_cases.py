from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bayes_demand_fcst.mcp_core.artifact_inspection import inspect_parquet_artifact
from bayes_demand_fcst.mcp_core.paths import PathBoundaryError, ProjectBoundary
from bayes_demand_fcst.mcp_core.project_inspection import load_pipeline_definition


def test_pipeline_definition_accepts_dvc_dict_path_entries(tmp_path: Path) -> None:
    path = tmp_path / "dvc.yaml"
    path.write_text(
        """stages:
  prepare:
    deps:
      - data/raw/input:
          cache: false
    outs:
      - data/interim/output:
          persist: true
  assemble:
    deps:
      - data/interim/output:
          cache: true
""",
        encoding="utf-8",
    )

    definition = load_pipeline_definition(path)

    assert definition.stage_for_path("data/interim/output") == "prepare"
    assert definition.affected_stages(stage_id="prepare") == ("assemble",)


def test_artifact_directory_rejects_file_symlink_escape(tmp_path: Path) -> None:
    project = tmp_path / "project"
    artifact = project / "data" / "processed" / "panel"
    artifact.mkdir(parents=True)
    outside = tmp_path / "outside.parquet"
    pq.write_table(pa.table({"value": [1]}), outside)
    (artifact / "part.parquet").symlink_to(outside)

    with pytest.raises(PathBoundaryError, match="escapes"):
        inspect_parquet_artifact(
            "ercot_hourly_panel",
            artifact,
            boundary=ProjectBoundary(project),
            relative_path="data/processed/panel",
        )
