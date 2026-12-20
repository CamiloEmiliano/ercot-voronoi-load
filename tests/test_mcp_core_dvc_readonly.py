import os
from pathlib import Path

import pytest

from bayes_demand_fcst.mcp_core.dvc_readonly import (
    DvcCommandError,
    DvcInspection,
    DvcOutputLimitError,
    DvcTimeoutError,
    DvcUnavailableError,
    ReadOnlyDvcInspector,
)
from bayes_demand_fcst.mcp_core.paths import PathBoundaryError, ProjectBoundary


def _fake_dvc(tmp_path: Path, body: str) -> Path:
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    executable = project / "fake-dvc"
    executable.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    executable.chmod(0o700)
    return executable


def test_dvc_inspector_uses_only_fixed_read_only_argv(tmp_path: Path) -> None:
    executable = _fake_dvc(
        tmp_path,
        "import json, sys\nprint(json.dumps(sys.argv[1:]))\n",
    )
    inspector = ReadOnlyDvcInspector(
        boundary=ProjectBoundary(executable.parent),
        executable=executable,
    )

    status = inspector.inspect(DvcInspection.PIPELINE_STATUS)
    dag = inspector.inspect(DvcInspection.PIPELINE_DAG)

    assert status.output == '["status", "--json", "--no-updates"]\n'
    assert dag.output == '["dag", "--mermaid"]\n'
    assert status.output_bytes == len(status.output.encode())


def test_dvc_inspector_rejects_unknown_command_values(tmp_path: Path) -> None:
    executable = _fake_dvc(tmp_path, "print('ok')\n")
    inspector = ReadOnlyDvcInspector(
        boundary=ProjectBoundary(executable.parent),
        executable=executable,
    )

    with pytest.raises(TypeError, match="DvcInspection"):
        inspector.inspect("repro")  # type: ignore[arg-type]


def test_dvc_inspector_times_out_and_terminates_process(tmp_path: Path) -> None:
    executable = _fake_dvc(
        tmp_path,
        "import time\nprint('started', flush=True)\ntime.sleep(5)\n",
    )
    inspector = ReadOnlyDvcInspector(
        boundary=ProjectBoundary(executable.parent),
        executable=executable,
        timeout_seconds=0.05,
    )

    with pytest.raises(DvcTimeoutError, match="timed out"):
        inspector.inspect(DvcInspection.PIPELINE_STATUS)


def test_dvc_inspector_caps_output_before_returning(tmp_path: Path) -> None:
    executable = _fake_dvc(
        tmp_path,
        "import sys\nsys.stdout.write('x' * 10000)\n",
    )
    inspector = ReadOnlyDvcInspector(
        boundary=ProjectBoundary(executable.parent),
        executable=executable,
        max_output_bytes=128,
    )

    with pytest.raises(DvcOutputLimitError, match="output limit"):
        inspector.inspect(DvcInspection.PIPELINE_DAG)


def test_dvc_inspector_reports_unavailable_and_failed_commands(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    boundary = ProjectBoundary(project)
    missing = ReadOnlyDvcInspector(
        boundary=boundary,
        executable=project / "missing-dvc",
    )
    with pytest.raises(DvcUnavailableError, match="unavailable"):
        missing.inspect(DvcInspection.PIPELINE_STATUS)

    executable = _fake_dvc(
        tmp_path,
        "import sys\nprint('failed', file=sys.stderr)\nraise SystemExit(3)\n",
    )
    failed = ReadOnlyDvcInspector(
        boundary=ProjectBoundary(executable.parent),
        executable=executable,
    )
    with pytest.raises(DvcCommandError, match="exit code 3"):
        failed.inspect(DvcInspection.PIPELINE_STATUS)


def test_dvc_inspector_rejects_executable_symlink_escape(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    external = tmp_path / "external-dvc"
    external.write_text("#!/usr/bin/env python3\nprint('no')\n", encoding="utf-8")
    external.chmod(0o700)
    link = project / "dvc-link"
    link.symlink_to(external)

    with pytest.raises(PathBoundaryError, match="escapes"):
        ReadOnlyDvcInspector(
            boundary=ProjectBoundary(project),
            executable=link,
        )


def test_dvc_inspector_rejects_non_positive_resource_limits(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    boundary = ProjectBoundary(project)

    with pytest.raises(ValueError, match="timeout_seconds"):
        ReadOnlyDvcInspector(boundary=boundary, timeout_seconds=0)
    with pytest.raises(ValueError, match="max_output_bytes"):
        ReadOnlyDvcInspector(boundary=boundary, max_output_bytes=0)
