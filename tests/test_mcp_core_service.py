from pathlib import Path
import shutil

import pytest

from bayes_demand_fcst.eda.investigation_adapter import (
    initialize_deterministic_fixture_investigation,
)
from bayes_demand_fcst.eda.profiling import profile_parquet_artifact
from bayes_demand_fcst.eda.records import save_evidence_record
from bayes_demand_fcst.eda.session_service import SessionService
from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.paths import PathBoundaryError
from bayes_demand_fcst.mcp_core.service import DirectInspectionService

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _service(tmp_path: Path) -> DirectInspectionService:
    project_root = tmp_path / "project"
    project_root.mkdir(exist_ok=True)
    return DirectInspectionService(project_root=project_root)


def test_direct_service_returns_static_registered_metadata(tmp_path: Path) -> None:
    service = _service(tmp_path)
    fixture = service.project_root / "tests" / "fixtures" / "eda_panel.parquet"
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE_PATH, fixture)

    artifact = service.inspect_artifact("eda_panel_fixture")
    contract = service.get_data_contract("weather_station_hourly_v1")
    check = service.inspect_check("inspect_timestamp_gaps")

    assert artifact.status is McpResultStatus.OK
    assert artifact.artifact_id == "eda_panel_fixture"
    assert artifact.value["relative_path"] == "tests/fixtures/eda_panel.parquet"
    assert contract.status is McpResultStatus.OK
    assert contract.value["version"] == 1
    assert check.status is McpResultStatus.OK
    assert check.value["check_id"] == "inspect_timestamp_gaps"


def test_direct_service_rejects_unknown_and_malformed_ids_without_paths(tmp_path: Path) -> None:
    service = _service(tmp_path)

    unknown = service.inspect_check("run_arbitrary_python")
    malformed = service.inspect_artifact("../../outside")

    assert unknown.status is McpResultStatus.UNAVAILABLE
    assert unknown.error is not None
    assert unknown.error.code is McpErrorCode.UNKNOWN_RESOURCE_ID
    assert malformed.status is McpResultStatus.ERROR
    assert malformed.resource_id == "invalid_input"
    assert malformed.error is not None
    assert malformed.error.code is McpErrorCode.INVALID_RESOURCE_ID
    assert "outside" not in malformed.to_dict().__str__()


def test_direct_service_summarizes_level1_report_from_authoritative_record(
    tmp_path: Path,
) -> None:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    service = _service(tmp_path)
    run_dir = save_evidence_record(
        service.reports_root,
        bundle,
        code_revision="stage1-test",
    )

    result = service.inspect_report(run_dir.name)

    assert result.status is McpResultStatus.OK
    assert result.resource_id == run_dir.name
    assert result.artifact_id == "eda_panel_fixture"
    assert result.value["run_id"] == run_dir.name
    assert result.value["finding_count"] == len(bundle.findings)
    assert result.value["executed_check_count"] == 0
    assert result.value["has_agent_response"] is False
    assert result.value["has_human_review"] is False
    assert [entry["finding_id"] for entry in result.evidence] == [
        finding.finding_id for finding in bundle.findings
    ]

    repeated = service.inspect_report(run_dir.name)
    assert repeated.result_id == result.result_id
    assert repeated.to_dict() == result.to_dict()


def test_direct_service_returns_stable_report_unavailable_and_invalid_record_errors(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)

    missing = service.inspect_report("eda_0123456789abcdef")
    malformed = service.inspect_report("../eda_0123456789abcdef")
    corrupt_dir = service.reports_root / "eda_deadbeefcafebabe"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "evidence.json").write_text("not-json", encoding="utf-8")
    corrupt = service.inspect_report(corrupt_dir.name)

    assert missing.error is not None
    assert missing.error.code is McpErrorCode.RESOURCE_UNAVAILABLE
    assert malformed.error is not None
    assert malformed.error.code is McpErrorCode.INVALID_RESOURCE_ID
    assert corrupt.status is McpResultStatus.ERROR
    assert corrupt.error is not None
    assert corrupt.error.code is McpErrorCode.INVALID_RESOURCE_RECORD


def test_direct_service_rejects_external_roots(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(PathBoundaryError, match="escapes"):
        DirectInspectionService(project_root=project, reports_root=outside)
    with pytest.raises(PathBoundaryError, match="escapes"):
        DirectInspectionService(project_root=project, sessions_root=outside)


def test_direct_service_rejects_report_session_and_artifact_symlink_escapes(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()

    service.reports_root.mkdir(parents=True)
    report_id = "eda_0123456789abcdef"
    (service.reports_root / report_id).symlink_to(outside, target_is_directory=True)
    report_result = service.inspect_report(report_id)

    service.sessions_root.mkdir(parents=True)
    session_id = "eda_session_fixture_v1"
    (service.sessions_root / session_id).symlink_to(outside, target_is_directory=True)
    session_result = service.inspect_session(session_id)

    artifact_path = service.project_root / "tests" / "fixtures" / "eda_panel.parquet"
    artifact_path.parent.mkdir(parents=True)
    external_file = outside / "eda_panel.parquet"
    external_file.write_bytes(b"outside")
    artifact_path.symlink_to(external_file)
    artifact_result = service.inspect_artifact("eda_panel_fixture")

    for result in (report_result, session_result, artifact_result):
        assert result.status is McpResultStatus.ERROR
        assert result.error is not None
        assert result.error.code is McpErrorCode.PATH_ESCAPE
        assert "outside" not in result.error.message


def test_direct_service_observes_session_without_mutating_persisted_state(
    tmp_path: Path,
) -> None:
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    service = _service(tmp_path)
    session_service = SessionService(
        project_root=service.project_root,
        sessions_root=service.sessions_root,
    )
    created = session_service.create(state)
    session_file = service.sessions_root / state.authorization.session_id / "session.json"
    history_file = next(
        (service.sessions_root / state.authorization.session_id / "history").iterdir()
    )
    before = (session_file.stat().st_mtime_ns, history_file.stat().st_mtime_ns)

    result = service.inspect_session(state.authorization.session_id)
    after = (session_file.stat().st_mtime_ns, history_file.stat().st_mtime_ns)

    assert result.status is McpResultStatus.OK
    assert result.resource_id == state.authorization.session_id
    assert result.artifact_id == "eda_panel_fixture"
    assert result.value["revision"] == created.revision
    assert result.value["state_digest"] == created.state_digest
    assert result.value["finding_count"] == len(state.finding_ids)
    assert before == after
    assert service.list_session_ids() == (state.authorization.session_id,)


def test_direct_service_does_not_create_missing_session_root(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sessions_root = service.sessions_root

    result = service.inspect_session("eda_session_fixture_v1")

    assert result.error is not None
    assert result.error.code is McpErrorCode.RESOURCE_UNAVAILABLE
    assert not sessions_root.exists()


def test_direct_service_rejects_corrupt_session_history(tmp_path: Path) -> None:
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    service = _service(tmp_path)
    SessionService(
        project_root=service.project_root,
        sessions_root=service.sessions_root,
    ).create(state)
    history_file = next(
        (service.sessions_root / state.authorization.session_id / "history").iterdir()
    )
    history_file.write_text("not-json", encoding="utf-8")

    result = service.inspect_session(state.authorization.session_id)

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is McpErrorCode.INVALID_RESOURCE_RECORD


@pytest.mark.parametrize("resource_id", ["", " session", "../../outside", "x" * 129])
def test_direct_service_rejects_every_malformed_session_id(
    tmp_path: Path, resource_id: str
) -> None:
    result = _service(tmp_path).inspect_session(resource_id)

    assert result.status is McpResultStatus.ERROR
    assert result.resource_id == "invalid_input"
    assert result.error is not None
    assert result.error.code is McpErrorCode.INVALID_RESOURCE_ID
