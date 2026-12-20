from pathlib import Path

import pytest

from bayes_demand_fcst.mcp_core.project_inspection import (
    MAX_PIPELINE_FILE_BYTES,
    MAX_STAGE_PATHS,
    ProjectInspectionError,
    load_pipeline_definition,
)


def test_pipeline_definition_rejects_oversized_authority(tmp_path: Path) -> None:
    path = tmp_path / "dvc.yaml"
    path.write_text("x" * (MAX_PIPELINE_FILE_BYTES + 1), encoding="utf-8")

    with pytest.raises(ProjectInspectionError, match="file size limit"):
        load_pipeline_definition(path)


def test_pipeline_definition_rejects_excessive_stage_paths(tmp_path: Path) -> None:
    path = tmp_path / "dvc.yaml"
    dependencies = "".join(f"      - dep-{index}\n" for index in range(MAX_STAGE_PATHS + 1))
    path.write_text("stages:\n  prepare:\n    deps:\n" + dependencies, encoding="utf-8")

    with pytest.raises(ProjectInspectionError, match="path limit"):
        load_pipeline_definition(path)
