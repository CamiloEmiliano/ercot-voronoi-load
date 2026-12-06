from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from bayes_demand_fcst.eda import (
    DeterministicInvestigationPlanner,
    HypothesisStatus,
    InvestigationAction,
    InvestigationActionKind,
    InvestigationAdapterError,
    InvestigationPhase,
    InvestigationStateSlice,
    SessionAuthorization,
    SessionBudgets,
    SessionHypothesis,
    SessionResourceUsage,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
    StopReason,
    begin_evidence_collection,
    build_state_slice,
    complete_evidence_collection,
    initialize_session,
    make_finding_id,
    parse_investigation_action,
    record_tool_result,
    run_deterministic_fixture_investigation,
    select_registered_check,
    validate_investigation_action,
)


PROJECT_ROOT = Path(__file__).parents[1]


def _finding_id(analysis_id: str = "timestamp_profile_v1") -> str:
    return make_finding_id("eda_panel_fixture", analysis_id, {"row_count": 48})


def _authorization() -> SessionAuthorization:
    return SessionAuthorization(
        session_id="eda_session_adapter_v1",
        question="What can the bounded fixture investigation establish?",
        artifact_ids=("eda_panel_fixture",),
        allowed_checks=("inspect_timestamp_gaps", "summarize_load_by_hour"),
        budgets=SessionBudgets(
            max_rounds=3,
            max_tool_calls=3,
            max_runtime_seconds=30,
            max_sample_rows=144,
            max_output_bytes=30_000,
        ),
        required_stop_conditions=tuple(StopReason),
        allow_plots=False,
        allow_followup_reports=False,
        known_contract_risks=("Fixture-only conclusions.",),
    )


def _selected_state():
    state = initialize_session(_authorization())
    state = begin_evidence_collection(state)
    return complete_evidence_collection(state, (_finding_id(),))


def _context() -> InvestigationStateSlice:
    return build_state_slice(_selected_state())


def _request() -> SessionToolRequest:
    return SessionToolRequest(
        request_id="request_1_inspect_timestamp_gaps",
        session_id=_authorization().session_id,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
        finding_ids=(_finding_id(),),
        predicted_runtime_seconds=5,
        predicted_sample_rows=48,
        predicted_output_bytes=10_000,
    )


def _result(request: SessionToolRequest) -> SessionToolResult:
    finding_id = _finding_id("timestamp_gaps_v1")
    return SessionToolResult(
        request_id=request.request_id,
        session_id=request.session_id,
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        evidence_run_id="eda_result_fixture_v1",
        status=SessionToolStatus.OK,
        parameters=request.parameters,
        finding_ids=(finding_id,),
        measured_values={"gap_count": 0},
        sampling={"selected_rows": 48},
        coverage={"coverage_fraction": 1.0},
        warnings=(),
        unresolved_contract_notes=(),
        resource_usage=SessionResourceUsage(
            runtime_seconds=1,
            sample_rows=48,
            output_bytes=1_000,
        ),
    )


def test_state_slice_is_compact_and_excludes_full_session_history() -> None:
    state = _selected_state()
    context = build_state_slice(state)

    payload = context.to_dict()

    assert payload["session_id"] == state.authorization.session_id
    assert payload["phase"] == "select_check"
    allowed_check_ids = {
        check_id
        for item in context.allowed_checks
        if isinstance((check_id := item["check_id"]), str)
    }
    assert allowed_check_ids == {
        "inspect_timestamp_gaps",
        "summarize_load_by_hour",
    }
    assert "tool_requests" not in payload
    assert "tool_results" not in payload
    assert "authorization" not in payload
    assert payload["remaining_budgets"] == {
        "rounds": 3,
        "tool_calls": 3,
        "runtime_seconds": 30,
        "sample_rows": 144,
        "output_bytes": 30_000,
    }


def test_state_slice_rejects_oversized_context() -> None:
    with pytest.raises(InvestigationAdapterError, match="context bound"):
        build_state_slice(_selected_state(), max_bytes=1)


def test_deterministic_planner_is_provider_independent_and_repeatable() -> None:
    planner = DeterministicInvestigationPlanner()
    context = _context()

    first = planner.propose(context)
    second = planner.propose(context)

    assert first == second
    assert first.action is InvestigationActionKind.SELECT_CHECK
    assert first.request == _request()
    serialized_request = first.to_dict()["request"]
    assert isinstance(serialized_request, dict)
    assert serialized_request["parameters"] == {"max_gap_hours": 2}


def test_provider_action_round_trips_through_strict_parser() -> None:
    context = _context()
    action = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Inspect the timestamp sequence first.",
        request=_request(),
    )

    parsed = parse_investigation_action(action.to_dict(), context)

    assert parsed == action


def test_provider_action_rejects_extra_fields() -> None:
    context = _context()
    payload = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Inspect timestamp gaps.",
        request=_request(),
    ).to_dict()
    payload["command"] = "python arbitrary.py"

    with pytest.raises(InvestigationAdapterError, match="exactly"):
        parse_investigation_action(payload, context)


def test_adapter_rejects_unapproved_check_and_artifact() -> None:
    context = _context()

    unapproved_check = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Run a nonexistent tool.",
        request=replace(_request(), check_id="run_arbitrary_python"),
    )
    with pytest.raises(InvestigationAdapterError, match="not authorized"):
        validate_investigation_action(unapproved_check, context)

    unapproved_artifact = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Read an unapproved path.",
        request=replace(_request(), artifact_id="other_artifact"),
    )
    with pytest.raises(InvestigationAdapterError, match="not authorized"):
        validate_investigation_action(unapproved_artifact, context)


def test_adapter_rejects_unobserved_finding_citations() -> None:
    context = _context()
    unknown_finding = _finding_id("unobserved_v1")
    action = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Use evidence that was not supplied.",
        request=replace(_request(), finding_ids=(unknown_finding,)),
    )

    with pytest.raises(InvestigationAdapterError, match="state slice"):
        validate_investigation_action(action, context)


def test_adapter_revalidates_registered_parameter_schema() -> None:
    action = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Use an invalid parameter.",
        request=replace(_request(), parameters={"max_gap_hours": 10_000}),
    )

    with pytest.raises(ValueError, match="between"):
        validate_investigation_action(action, _context())


def test_adapter_rejects_budget_expansion() -> None:
    action = InvestigationAction(
        action=InvestigationActionKind.SELECT_CHECK,
        rationale="Predict too many rows.",
        request=replace(_request(), predicted_sample_rows=145),
    )

    with pytest.raises(InvestigationAdapterError, match="remaining budget"):
        validate_investigation_action(action, _context())


def test_planner_proposes_cited_interpretation_after_first_check() -> None:
    request = _request()
    executing = select_registered_check(_selected_state(), request)
    evaluated = record_tool_result(executing, _result(request))
    context = build_state_slice(evaluated)

    action = DeterministicInvestigationPlanner().propose(context)

    assert action.action is InvestigationActionKind.SELECT_CHECK
    assert action.request is not None
    assert action.request.check_id == "summarize_load_by_hour"
    assert action.hypothesis is not None
    assert action.hypothesis.status is HypothesisStatus.ACTIVE
    assert action.hypothesis.supporting_finding_ids == context.latest_finding_ids


def test_deterministic_fixture_investigation_completes_without_network() -> None:
    state = run_deterministic_fixture_investigation(project_root=PROJECT_ROOT)

    assert state.phase is InvestigationPhase.STOPPED
    assert {request.check_id for request in state.tool_requests} == {
        "inspect_timestamp_gaps",
        "summarize_load_by_hour",
    }
    assert {result.status for result in state.tool_results} == {SessionToolStatus.OK}
    assert len(state.finding_ids) == 9
    assert len(state.hypotheses) == 1
    assert state.stop is not None
    assert state.stop.reason is StopReason.EVIDENCE_STANDARD_MET
    assert state.final_summary is not None
    assert "fixture investigation" in state.final_summary.lower()
    assert state.budget_usage.rounds == 2
    assert state.budget_usage.tool_calls == 2


def test_adapter_planner_cannot_access_full_state_payload() -> None:
    class RecordingPlanner:
        def __init__(self) -> None:
            self.context: InvestigationStateSlice | None = None

        def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
            self.context = context
            return DeterministicInvestigationPlanner().propose(context)

    planner = RecordingPlanner()
    run_deterministic_fixture_investigation(
        project_root=PROJECT_ROOT,
        planner=planner,
    )

    assert planner.context is not None
    assert not hasattr(planner.context, "tool_results")
    assert not hasattr(planner.context, "authorization")
