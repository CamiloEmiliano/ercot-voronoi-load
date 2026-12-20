import json
from pathlib import Path

from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.dvc_readonly import ReadOnlyDvcInspector
from bayes_demand_fcst.mcp_core.paths import ProjectBoundary
from bayes_demand_fcst.mcp_core.service import DirectInspectionService


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "dvc.yaml").write_text(
        """stages:
  prepare_fixture:
    outs:
      - tests/fixtures/eda_panel.parquet
  assemble_panel:
    deps:
      - tests/fixtures/eda_panel.parquet
    outs:
      - data/processed/ercot_hourly_panel
  model_ready:
    deps:
      - data/processed/ercot_hourly_panel
""",
        encoding="utf-8",
    )
    return project


def _fake_dvc(project: Path, payload: object) -> Path:
    executable = project / "fake-dvc"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        + f"print({json.dumps(json.dumps(payload))})\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    return executable


def _service(project: Path, payload: object) -> DirectInspectionService:
    boundary = ProjectBoundary(project)
    return DirectInspectionService(
        project_root=project,
        dvc_inspector=ReadOnlyDvcInspector(
            boundary=boundary,
            executable=_fake_dvc(project, payload),
        ),
    )


def test_direct_pipeline_status_matches_fixed_dvc_json(tmp_path: Path) -> None:
    project = _project(tmp_path)
    service = _service(
        project,
        {
            "assemble_panel": [
                {
                    "changed deps": {
                        "tests/fixtures/eda_panel.parquet": "modified"
                    }
                }
            ]
        },
    )

    result = service.get_pipeline_status()

    assert result.status is McpResultStatus.OK
    assert result.resource_id == "pipeline_status"
    assert result.value == {
        "schema_version": 1,
        "total_stage_count": 3,
        "changed_stage_count": 1,
        "unchanged_stage_count": 2,
        "changed_stages": [
            {
                "stage_id": "assemble_panel",
                "changed_dependency_count": 1,
                "changed_output_count": 0,
                "changed_dependencies": ["tests/fixtures/eda_panel.parquet"],
                "changed_outputs": [],
            }
        ],
    }


def test_direct_pipeline_status_maps_invalid_dvc_json(tmp_path: Path) -> None:
    project = _project(tmp_path)
    executable = project / "fake-dvc"
    executable.write_text("#!/usr/bin/env python3\nprint('not-json')\n", encoding="utf-8")
    executable.chmod(0o700)
    service = DirectInspectionService(
        project_root=project,
        dvc_inspector=ReadOnlyDvcInspector(
            boundary=ProjectBoundary(project), executable=executable
        ),
    )

    result = service.get_pipeline_status()

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is McpErrorCode.INVALID_RESOURCE_RECORD


def test_affected_stages_accepts_stage_and_artifact_ids(tmp_path: Path) -> None:
    project = _project(tmp_path)
    service = _service(project, {})

    by_stage = service.plan_affected_stages("prepare_fixture")
    by_artifact = service.plan_affected_stages("eda_panel_fixture")

    assert by_stage.status is McpResultStatus.OK
    assert by_stage.value["root_kind"] == "stage"
    assert by_stage.value["root_stage"] == "prepare_fixture"
    assert by_stage.value["affected_stages"] == ["assemble_panel", "model_ready"]
    assert by_artifact.status is McpResultStatus.OK
    assert by_artifact.value["root_kind"] == "artifact"
    assert by_artifact.value["root_stage"] == "prepare_fixture"
    assert by_artifact.value["affected_stages"] == ["assemble_panel", "model_ready"]


def test_affected_stages_reports_nonproduced_registered_artifact_as_blocked(
    tmp_path: Path,
) -> None:
    service = _service(_project(tmp_path), {})

    result = service.plan_affected_stages("load_hourly")

    assert result.status is McpResultStatus.BLOCKED
    assert result.resource_id == "load_hourly"
    assert result.value["root_stage"] is None
    assert result.value["affected_stages"] == []
    assert result.unresolved_decisions


def test_affected_stages_rejects_unknown_and_malformed_ids(tmp_path: Path) -> None:
    service = _service(_project(tmp_path), {})

    unknown = service.plan_affected_stages("unknown_stage")
    malformed = service.plan_affected_stages("../prepare_fixture")

    assert unknown.status is McpResultStatus.UNAVAILABLE
    assert unknown.error is not None
    assert unknown.error.code is McpErrorCode.UNKNOWN_RESOURCE_ID
    assert malformed.status is McpResultStatus.ERROR
    assert malformed.error is not None
    assert malformed.error.code is McpErrorCode.INVALID_RESOURCE_ID
