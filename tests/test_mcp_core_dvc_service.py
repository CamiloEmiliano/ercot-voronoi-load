from pathlib import Path

import pytest

from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.dvc_readonly import DvcInspection, ReadOnlyDvcInspector
from bayes_demand_fcst.mcp_core.paths import ProjectBoundary
from bayes_demand_fcst.mcp_core.registry import ResourceRegistry
from bayes_demand_fcst.mcp_core.service import DirectInspectionService


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    return project


def _executable(project: Path, body: str) -> Path:
    executable = project / "fake-dvc"
    executable.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    executable.chmod(0o700)
    return executable


def _service(project: Path, executable: Path, **kwargs: object) -> DirectInspectionService:
    boundary = ProjectBoundary(project)
    inspector = ReadOnlyDvcInspector(
        boundary=boundary,
        executable=executable,
        **kwargs,
    )
    return DirectInspectionService(project_root=project, dvc_inspector=inspector)


def test_direct_service_returns_bounded_dvc_result(tmp_path: Path) -> None:
    project = _project(tmp_path)
    executable = _executable(project, "print('{\"changed\": []}')\n")
    service = _service(project, executable, max_output_bytes=128)

    result = service.inspect_dvc(DvcInspection.PIPELINE_STATUS)

    assert result.status is McpResultStatus.OK
    assert result.resource_kind.value == "pipeline"
    assert result.resource_id == "pipeline_status"
    assert result.value == {
        "inspection": "pipeline_status",
        "exit_code": 0,
        "output": '{"changed": []}\n',
        "output_bytes": 16,
    }
    assert result.evidence == (
        {
            "source": "bayes_demand_fcst.mcp_core.dvc_readonly",
            "resource_id": "pipeline_status",
        },
    )
    assert ResourceRegistry().list_ids(result.resource_kind) == (
        "pipeline_status",
        "pipeline_dag",
    )


@pytest.mark.parametrize(
    ("body", "options", "expected"),
    [
        (
            "import time\nprint('started', flush=True)\ntime.sleep(5)\n",
            {"timeout_seconds": 0.05},
            McpErrorCode.SUBPROCESS_TIMEOUT,
        ),
        (
            "import sys\nsys.stdout.write('x' * 1000)\n",
            {"max_output_bytes": 32},
            McpErrorCode.OUTPUT_LIMIT_EXCEEDED,
        ),
        (
            "raise SystemExit(2)\n",
            {},
            McpErrorCode.SUBPROCESS_FAILED,
        ),
    ],
)
def test_direct_service_maps_bounded_dvc_failures(
    tmp_path: Path,
    body: str,
    options: dict[str, object],
    expected: McpErrorCode,
) -> None:
    project = _project(tmp_path)
    service = _service(project, _executable(project, body), **options)

    result = service.inspect_dvc(DvcInspection.PIPELINE_DAG)

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is expected
    assert "Traceback" not in result.error.message


def test_direct_service_maps_unavailable_dvc_dependency(tmp_path: Path) -> None:
    project = _project(tmp_path)
    service = _service(project, project / "missing-dvc")

    result = service.inspect_dvc(DvcInspection.PIPELINE_STATUS)

    assert result.status is McpResultStatus.UNAVAILABLE
    assert result.error is not None
    assert result.error.code is McpErrorCode.DEPENDENCY_UNAVAILABLE
