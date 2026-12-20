import json
from pathlib import Path
import shutil

from bayes_demand_fcst.eda.investigation_adapter import (
    initialize_deterministic_fixture_investigation,
)
from bayes_demand_fcst.eda.session_service import SessionService
from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.service import DirectInspectionService

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _started(tmp_path: Path):
    project = tmp_path / "project"
    fixture = project / "tests" / "fixtures" / "eda_panel.parquet"
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE_PATH, fixture)
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    session_service = SessionService(project_root=project, sessions_root=project / "sessions")
    started = session_service.create(state)
    direct = DirectInspectionService(
        project_root=project, sessions_root=project / "sessions"
    )
    return project, fixture, direct, session_service, started


def _call(service: DirectInspectionService, started, **overrides):
    values = {
        "session_id": started.state.authorization.session_id,
        "expected_revision": started.revision,
        "check_id": "inspect_timestamp_gaps",
        "artifact_id": "eda_panel_fixture",
        "parameters": {"max_gap_hours": 2},
    }
    values.update(overrides)
    return service.run_registered_readonly_check(**values)


def test_direct_service_runs_authorized_check_without_mutating_artifact(
    tmp_path: Path,
) -> None:
    project, fixture, direct, session_service, started = _started(tmp_path)
    before = (fixture.read_bytes(), fixture.stat().st_mtime_ns)

    result = _call(direct, started)

    completed = session_service.observe_snapshot(started.state.authorization.session_id)
    tool_result = completed.state.tool_results[-1]
    assert result.status is McpResultStatus.OK
    assert result.resource_kind.value == "session"
    assert result.resource_id == started.state.authorization.session_id
    assert result.artifact_id == "eda_panel_fixture"
    assert result.value["revision"] == completed.revision
    assert result.value["state_digest"] == completed.state_digest
    assert result.value["tool_result"]["request_id"] == tool_result.request_id
    assert result.value["tool_result"]["finding_ids"] == list(tool_result.finding_ids)
    assert "selected_files" not in result.value["tool_result"]["sampling"]
    assert result.value["tool_result"]["sampling"]["selected_file_count"] == 1
    assert str(project) not in json.dumps(result.to_dict())
    assert (fixture.read_bytes(), fixture.stat().st_mtime_ns) == before


def test_direct_service_rejects_stale_unauthorized_and_invalid_requests(
    tmp_path: Path,
) -> None:
    _, _, direct, session_service, started = _started(tmp_path)
    session_id = started.state.authorization.session_id

    unauthorized = _call(
        direct,
        started,
        check_id="summarize_temperature_bands",
        parameters={"value_column": "tmpf_regional", "band_width_f": 5},
    )
    invalid = _call(
        direct,
        started,
        parameters={"path": "../../outside"},
    )

    assert unauthorized.status is McpResultStatus.BLOCKED
    assert unauthorized.error is not None
    assert unauthorized.error.code is McpErrorCode.SESSION_CHECK_UNAUTHORIZED
    assert invalid.status is McpResultStatus.ERROR
    assert invalid.error is not None
    assert invalid.error.code is McpErrorCode.INVALID_SESSION_CHECK_REQUEST
    unchanged = session_service.observe_snapshot(session_id)
    assert unchanged == started
    assert unchanged.state.tool_requests == ()

    completed_result = _call(direct, started)
    assert completed_result.status is McpResultStatus.OK
    stale = _call(direct, started)
    assert stale.status is McpResultStatus.BLOCKED
    assert stale.error is not None
    assert stale.error.code is McpErrorCode.SESSION_CONFLICT
    completed = session_service.observe_snapshot(session_id)
    not_ready = direct.run_registered_readonly_check(
        session_id=session_id,
        expected_revision=completed.revision,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
    )
    assert not_ready.status is McpResultStatus.BLOCKED
    assert not_ready.error is not None
    assert not_ready.error.code is McpErrorCode.SESSION_CHECK_NOT_READY


def test_direct_service_returns_bounded_unavailable_check_result(
    tmp_path: Path,
) -> None:
    _, fixture, direct, session_service, started = _started(tmp_path)
    fixture.unlink()

    result = _call(direct, started)

    assert result.status is McpResultStatus.UNAVAILABLE
    assert result.error is not None
    assert result.error.code is McpErrorCode.RESOURCE_UNAVAILABLE
    assert "parquet" not in result.error.message.lower()
    completed = session_service.observe_snapshot(started.state.authorization.session_id)
    assert completed.state.tool_results[-1].status.value == "unavailable"
    assert result.unresolved_decisions == (
        "The authorized check could not return deterministic evidence.",
    )


def test_direct_service_rejects_missing_session_without_creating_root(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    direct = DirectInspectionService(
        project_root=project, sessions_root=project / "reports" / "eda_sessions"
    )
    sessions_root = project / "reports" / "eda_sessions"

    result = direct.run_registered_readonly_check(
        session_id="missing_session_v1",
        expected_revision=1,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
    )

    assert result.status is McpResultStatus.UNAVAILABLE
    assert result.error is not None
    assert result.error.code is McpErrorCode.RESOURCE_UNAVAILABLE
    assert not sessions_root.exists()
def test_direct_service_rejects_unknown_session_under_existing_root(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    sessions_root = project / "reports" / "eda_sessions"
    sessions_root.mkdir(parents=True)
    direct = DirectInspectionService(project_root=project)

    result = direct.run_registered_readonly_check(
        session_id="missing_session_v1",
        expected_revision=1,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
    )

    assert result.status is McpResultStatus.UNAVAILABLE
    assert result.error is not None
    assert result.error.code is McpErrorCode.RESOURCE_UNAVAILABLE
