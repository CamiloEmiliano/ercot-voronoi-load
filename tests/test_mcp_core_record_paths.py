from pathlib import Path

from bayes_demand_fcst.eda.investigation_adapter import (
    initialize_deterministic_fixture_investigation,
)
from bayes_demand_fcst.eda.profiling import profile_parquet_artifact
from bayes_demand_fcst.eda.records import save_evidence_record
from bayes_demand_fcst.eda.session_service import SessionService
from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.service import DirectInspectionService

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _service(tmp_path: Path) -> DirectInspectionService:
    project = tmp_path / "project"
    project.mkdir()
    return DirectInspectionService(project_root=project)


def _tree_snapshot(root: Path) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        sorted(
            (
                str(path.relative_to(root)),
                path.stat().st_size,
                path.stat().st_mtime_ns,
            )
            for path in root.rglob("*")
            if path.is_file()
        )
    )


def test_direct_service_rejects_report_record_file_symlink_escape(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_dir = save_evidence_record(
        service.reports_root,
        bundle,
        code_revision="stage2-nested-path-test",
    )
    evidence_path = run_dir / "evidence.json"
    external = tmp_path / "external-evidence.json"
    evidence_path.rename(external)
    evidence_path.symlink_to(external)

    result = service.inspect_report(run_dir.name)

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is McpErrorCode.PATH_ESCAPE


def test_direct_service_rejects_session_history_file_symlink_escape(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    SessionService(
        project_root=service.project_root,
        sessions_root=service.sessions_root,
    ).create(state)
    history_path = next(
        (service.sessions_root / state.authorization.session_id / "history").glob("*.json")
    )
    external = tmp_path / "external-event.json"
    history_path.rename(external)
    history_path.symlink_to(external)

    result = service.inspect_session(state.authorization.session_id)

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is McpErrorCode.PATH_ESCAPE


def test_session_listing_omits_escaped_session_directories(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    external_root = tmp_path / "external-sessions"
    SessionService(project_root=PROJECT_ROOT, sessions_root=external_root).create(state)
    service.sessions_root.mkdir(parents=True)
    (service.sessions_root / state.authorization.session_id).symlink_to(
        external_root / state.authorization.session_id,
        target_is_directory=True,
    )

    assert state.authorization.session_id not in service.list_session_ids()


def test_session_snapshot_does_not_create_lock_or_modify_record_tree(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    SessionService(
        project_root=service.project_root,
        sessions_root=service.sessions_root,
    ).create(state)
    lock_dir = service.sessions_root / ".locks"
    for lock_path in lock_dir.iterdir():
        lock_path.unlink()
    lock_dir.rmdir()
    before = _tree_snapshot(service.sessions_root)

    result = service.inspect_session(state.authorization.session_id)

    assert result.status is McpResultStatus.OK
    assert not lock_dir.exists()
    assert _tree_snapshot(service.sessions_root) == before
