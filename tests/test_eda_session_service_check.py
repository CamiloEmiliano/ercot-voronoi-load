from pathlib import Path
import shutil

import pytest

from bayes_demand_fcst.eda import (
    InvestigationPhase,
    SessionConflictError,
    SessionToolRequest,
    execute_session_check,
    initialize_deterministic_fixture_investigation,
    record_tool_result,
    select_registered_check,
)
from bayes_demand_fcst.eda.session_service import SessionService

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _service(project: Path) -> SessionService:
    fixture = project / "tests" / "fixtures" / "eda_panel.parquet"
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE_PATH, fixture)
    return SessionService(project_root=project, sessions_root=project / "sessions")


def _started(project: Path):
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    service = _service(project)
    return service, service.create(state)


def _request(snapshot) -> SessionToolRequest:
    return SessionToolRequest(
        request_id="request_stage6_direct_v1",
        session_id=snapshot.state.authorization.session_id,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
        finding_ids=snapshot.state.finding_ids,
        predicted_runtime_seconds=5,
        predicted_sample_rows=48,
        predicted_output_bytes=10_000,
    )


def test_service_executes_one_registered_check_with_direct_parity(tmp_path: Path) -> None:
    service, started = _started(tmp_path)
    request = _request(started)

    selected = select_registered_check(started.state, request)
    direct_result = execute_session_check(selected, project_root=service.project_root)
    expected_state = record_tool_result(selected, direct_result)

    actual = service.run_registered_readonly_check(
        request,
        expected_revision=started.revision,
    )

    assert actual.revision == started.revision + 1
    assert actual.state.tool_requests[-1] == request
    assert actual.state.tool_results[-1] == direct_result
    assert actual.state.budget_usage == expected_state.budget_usage
    assert actual.state.finding_ids == expected_state.finding_ids
    assert actual.state.phase is InvestigationPhase.EVALUATE_EVIDENCE
    assert service.observe_snapshot(request.session_id) == actual


def test_service_rejects_stale_revision_without_second_execution(tmp_path: Path) -> None:
    service, started = _started(tmp_path)
    request = _request(started)
    completed = service.run_registered_readonly_check(
        request,
        expected_revision=started.revision,
    )

    with pytest.raises(SessionConflictError, match="Stale revision"):
        service.run_registered_readonly_check(
            request,
            expected_revision=started.revision,
        )

    observed = service.observe_snapshot(request.session_id)
    assert observed == completed
    assert len(observed.state.tool_requests) == 1
    assert len(observed.state.tool_results) == 1


def test_service_rejects_authorization_budget_and_parameter_expansion(
    tmp_path: Path,
) -> None:
    service, started = _started(tmp_path)
    variants = (
        _request(started).__class__(
            request_id="request_unauthorized_check",
            session_id=started.state.authorization.session_id,
            check_id="summarize_temperature_bands",
            artifact_id="eda_panel_fixture",
            parameters={"value_column": "tmpf_regional", "band_width_f": 5},
            finding_ids=started.state.finding_ids,
            predicted_runtime_seconds=5,
            predicted_sample_rows=48,
            predicted_output_bytes=10_000,
        ),
        SessionToolRequest(
            request_id="request_unauthorized_artifact",
            session_id=started.state.authorization.session_id,
            check_id="inspect_timestamp_gaps",
            artifact_id="load_hourly",
            parameters={"max_gap_hours": 2},
            finding_ids=started.state.finding_ids,
            predicted_runtime_seconds=5,
            predicted_sample_rows=48,
            predicted_output_bytes=10_000,
        ),
        SessionToolRequest(
            request_id="request_over_budget",
            session_id=started.state.authorization.session_id,
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"max_gap_hours": 2},
            finding_ids=started.state.finding_ids,
            predicted_runtime_seconds=5,
            predicted_sample_rows=145,
            predicted_output_bytes=10_000,
        ),
        SessionToolRequest(
            request_id="request_invalid_parameter",
            session_id=started.state.authorization.session_id,
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"path": "../../outside"},
            finding_ids=started.state.finding_ids,
            predicted_runtime_seconds=5,
            predicted_sample_rows=48,
            predicted_output_bytes=10_000,
        ),
    )

    for request in variants:
        with pytest.raises((ValueError, RuntimeError)):
            service.run_registered_readonly_check(
                request,
                expected_revision=started.revision,
            )
        unchanged = service.observe_snapshot(started.state.authorization.session_id)
        assert unchanged == started
        assert unchanged.state.tool_requests == ()
        assert unchanged.state.tool_results == ()
