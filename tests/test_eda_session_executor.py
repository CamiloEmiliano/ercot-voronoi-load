from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from bayes_demand_fcst.eda import (
    InvestigationPhase,
    SessionAuthorization,
    SessionBudgets,
    SessionExecutionError,
    SessionToolRequest,
    SessionToolStatus,
    StopReason,
    begin_evidence_collection,
    complete_evidence_collection,
    continue_session,
    execute_session_check,
    initialize_session,
    make_finding_id,
    record_tool_result,
    select_registered_check,
)
from bayes_demand_fcst.eda.contracts import JSONValue


PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _finding_id() -> str:
    return make_finding_id("eda_panel_fixture", "timestamp_profile_v1", {"row_count": 48})


def _authorization(
    *,
    check_id: str = "inspect_timestamp_gaps",
    artifact_id: str = "eda_panel_fixture",
    max_runtime_seconds: int = 30,
    max_rows: int = 10_000,
    max_output_bytes: int = 100_000,
) -> SessionAuthorization:
    return SessionAuthorization(
        session_id="eda_session_executor_v1",
        question="Can a registered check run within session bounds?",
        artifact_ids=(artifact_id,),
        allowed_checks=(check_id,),
        budgets=SessionBudgets(
            max_rounds=2,
            max_tool_calls=2,
            max_runtime_seconds=max_runtime_seconds,
            max_sample_rows=max_rows,
            max_output_bytes=max_output_bytes,
        ),
        required_stop_conditions=(StopReason.EVIDENCE_STANDARD_MET,),
        allow_plots=True,
        allow_followup_reports=False,
        known_contract_risks=("Fixture-only execution.",),
    )


def _request(
    *,
    check_id: str = "inspect_timestamp_gaps",
    artifact_id: str = "eda_panel_fixture",
    parameters: dict[str, JSONValue] | None = None,
    predicted_runtime_seconds: int = 5,
    predicted_rows: int = 48,
    predicted_output_bytes: int = 100_000,
) -> SessionToolRequest:
    return SessionToolRequest(
        request_id="request_timestamp_gaps_v1",
        session_id=_authorization(check_id=check_id, artifact_id=artifact_id).session_id,
        check_id=check_id,
        artifact_id=artifact_id,
        parameters={"max_gap_hours": 6} if parameters is None else parameters,
        finding_ids=(_finding_id(),),
        predicted_runtime_seconds=predicted_runtime_seconds,
        predicted_sample_rows=predicted_rows,
        predicted_output_bytes=predicted_output_bytes,
    )


def _executing_state(
    *,
    authorization: SessionAuthorization | None = None,
    request: SessionToolRequest | None = None,
):
    selected_authorization = authorization or _authorization()
    selected_request = request or _request()
    state = initialize_session(selected_authorization)
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    return select_registered_check(state, selected_request)


def test_session_executor_runs_registered_check_and_preserves_source() -> None:
    before = sha256(FIXTURE_PATH.read_bytes()).hexdigest()
    state = _executing_state()

    result = execute_session_check(state, project_root=PROJECT_ROOT)
    evaluated = record_tool_result(state, result)

    assert result.status is SessionToolStatus.OK
    assert result.check_id == "inspect_timestamp_gaps"
    assert result.artifact_id == "eda_panel_fixture"
    assert result.finding_ids == (result.finding_ids[0],)
    assert result.measured_values["gap_count"] == 0
    assert result.sampling["selected_rows"] == 48
    assert result.coverage["coverage_fraction"] == 1.0
    assert result.resource_usage.sample_rows == 48
    assert result.resource_usage.output_bytes > 0
    assert result.resource_usage.runtime_seconds <= 5
    assert state.phase is InvestigationPhase.EXECUTE_CHECK
    assert state.tool_results == ()
    assert evaluated.phase is InvestigationPhase.EVALUATE_EVIDENCE
    assert evaluated.tool_results == (result,)
    assert sha256(FIXTURE_PATH.read_bytes()).hexdigest() == before


def test_session_executes_multiple_registered_checks_under_one_authorization() -> None:
    authorization = replace(
        _authorization(max_output_bytes=20_000),
        allowed_checks=("inspect_timestamp_gaps", "summarize_load_by_hour"),
    )
    first_request = replace(_request(), predicted_output_bytes=10_000)
    second_request = replace(
        first_request,
        request_id="request_load_by_hour_v1",
        check_id="summarize_load_by_hour",
        parameters={"value_column": "load_mw"},
        predicted_output_bytes=10_000,
    )
    state = _executing_state(authorization=authorization, request=first_request)
    first_result = execute_session_check(state, project_root=PROJECT_ROOT)
    state = record_tool_result(state, first_result)
    state = begin_evidence_collection(continue_session(state))
    state = complete_evidence_collection(state, ())
    state = select_registered_check(state, second_request)

    second_result = execute_session_check(state, project_root=PROJECT_ROOT)
    state = record_tool_result(state, second_result)

    assert first_result.status is SessionToolStatus.OK
    assert second_result.status is SessionToolStatus.OK
    assert {request.check_id for request in state.tool_requests} == {
        "inspect_timestamp_gaps",
        "summarize_load_by_hour",
    }
    assert {result.request_id for result in state.tool_results} == {
        "request_timestamp_gaps_v1",
        "request_load_by_hour_v1",
    }
    assert state.budget_usage.tool_calls == 2
    assert state.budget_usage.rounds == 2


def test_session_executor_applies_tighter_session_row_limit() -> None:
    authorization = _authorization(max_rows=17)
    request = _request(predicted_rows=17)
    state = _executing_state(authorization=authorization, request=request)

    result = execute_session_check(state, project_root=PROJECT_ROOT)

    assert result.status is SessionToolStatus.OK
    assert result.sampling["selected_rows"] == 17
    assert result.resource_usage.sample_rows == 17


def test_session_executor_rejects_wrong_phase() -> None:
    state = initialize_session(_authorization())

    with pytest.raises(SessionExecutionError, match="execute_check"):
        execute_session_check(state, project_root=PROJECT_ROOT)


def test_session_executor_revalidates_parameter_schema() -> None:
    authorization = _authorization()
    request = replace(_request(), parameters={"max_gap_hours": 10_000})
    state = _executing_state(authorization=authorization, request=request)

    with pytest.raises(ValueError, match="between"):
        execute_session_check(state, project_root=PROJECT_ROOT)


def test_session_executor_rejects_unknown_and_unallowed_checks() -> None:
    unknown_authorization = _authorization(check_id="run_arbitrary_python")
    unknown_request = _request(
        check_id="run_arbitrary_python",
        parameters={},
    )
    unknown_state = _executing_state(
        authorization=unknown_authorization,
        request=unknown_request,
    )

    with pytest.raises(ValueError, match="unknown check_id"):
        execute_session_check(unknown_state, project_root=PROJECT_ROOT)

    disallowed_authorization = _authorization(
        check_id="summarize_load_by_hour",
        artifact_id="load_hourly",
    )
    disallowed_request = _request(
        check_id="summarize_load_by_hour",
        artifact_id="load_hourly",
        parameters={"value_column": "load_mw"},
    )
    disallowed_state = _executing_state(
        authorization=disallowed_authorization,
        request=disallowed_request,
    )

    with pytest.raises(ValueError, match="not allowed"):
        execute_session_check(disallowed_state, project_root=PROJECT_ROOT)


def test_session_executor_reports_unavailable_artifact(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
        {"eda_panel_fixture": "missing.parquet"},
    )
    state = _executing_state()

    result = execute_session_check(state, project_root=tmp_path)

    assert result.status is SessionToolStatus.UNAVAILABLE
    assert result.finding_ids == ()
    assert result.measured_values == {}
    assert "No Parquet files" in result.unresolved_contract_notes[0]


def test_session_executor_reports_runner_error_without_fallback(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "missing_timestamp_column.parquet"
    pd.DataFrame({"load_mw": [1.0, 2.0]}).to_parquet(artifact_path, index=False)
    monkeypatch.setattr(
        "bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
        {"eda_panel_fixture": "missing_timestamp_column.parquet"},
    )
    state = _executing_state()

    result = execute_session_check(state, project_root=tmp_path)

    assert result.status is SessionToolStatus.ERROR
    assert result.finding_ids == ()
    assert "requires timestamp_utc" in result.unresolved_contract_notes[0]


def test_session_executor_withholds_result_when_output_prediction_is_too_small() -> None:
    authorization = _authorization(max_output_bytes=100_000)
    request = replace(_request(), predicted_output_bytes=1)
    state = _executing_state(authorization=authorization, request=request)

    result = execute_session_check(state, project_root=PROJECT_ROOT)

    assert result.status is SessionToolStatus.BLOCKED
    assert result.finding_ids == ()
    assert result.measured_values == {}
    assert any("output size" in warning for warning in result.warnings)


def test_session_executor_saturates_actual_runtime_overrun(monkeypatch) -> None:
    authorization = _authorization(max_runtime_seconds=5)
    request = _request(predicted_runtime_seconds=5)
    state = _executing_state(authorization=authorization, request=request)
    observed_times = iter((0.0, 6.0))
    monkeypatch.setattr(
        "bayes_demand_fcst.eda.session_executor.perf_counter",
        lambda: next(observed_times),
    )

    result = execute_session_check(state, project_root=PROJECT_ROOT)
    recorded = record_tool_result(state, result)

    assert result.status is SessionToolStatus.BLOCKED
    assert result.resource_usage.runtime_seconds == 5
    assert result.coverage["observed_runtime_seconds"] == 6
    assert result.coverage["accounted_runtime_seconds"] == 5
    assert recorded.phase is InvestigationPhase.BLOCKED
    assert recorded.budget_usage.runtime_seconds == 5


def test_session_executor_saturates_output_budget_overrun() -> None:
    authorization = _authorization(max_output_bytes=1)
    request = replace(_request(), predicted_output_bytes=1)
    state = _executing_state(authorization=authorization, request=request)

    result = execute_session_check(state, project_root=PROJECT_ROOT)
    recorded = record_tool_result(state, result)

    assert result.status is SessionToolStatus.BLOCKED
    assert result.resource_usage.output_bytes == 0
    observed_output = result.coverage["observed_output_bytes"]
    assert isinstance(observed_output, int)
    assert observed_output > 1
    assert recorded.phase is InvestigationPhase.BLOCKED
    assert recorded.budget_usage.output_bytes == 0


def test_registry_limits_cannot_be_expanded_by_session_request() -> None:
    state = _executing_state(
        authorization=_authorization(max_rows=200_000),
        request=replace(_request(), predicted_sample_rows=150_000),
    )

    result = execute_session_check(state, project_root=PROJECT_ROOT)

    assert result.status is SessionToolStatus.OK
    assert result.resource_usage.sample_rows == 48
