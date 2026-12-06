from __future__ import annotations

from dataclasses import replace

import pytest

from bayes_demand_fcst.eda import (
    HypothesisStatus,
    InvestigationPhase,
    InvestigationState,
    SessionAuthorization,
    SessionBudgetUsage,
    SessionBudgets,
    SessionHypothesis,
    SessionPolicyAction,
    SessionPolicyError,
    SessionResourceUsage,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
    StopReason,
    begin_evidence_collection,
    complete_evidence_collection,
    continue_session,
    evaluate_session_progress,
    initialize_session,
    make_check_signature,
    make_finding_id,
    make_session_stop,
    record_hypothesis,
    record_tool_result,
    select_registered_check,
)
from bayes_demand_fcst.eda.contracts import JSONValue


ALL_STOP_REASONS = tuple(StopReason)


def _finding_id(analysis_id: str = "timestamp_profile_v1") -> str:
    return make_finding_id("artifact_fixture_v1", analysis_id, {"row_count": 48})


def _authorization(
    *,
    max_rounds: int = 3,
    max_tool_calls: int = 3,
    max_runtime_seconds: int = 30,
    max_sample_rows: int = 10_000,
    max_output_bytes: int = 100_000,
    required_stop_conditions: tuple[StopReason, ...] = ALL_STOP_REASONS,
) -> SessionAuthorization:
    return SessionAuthorization(
        session_id="eda_session_policy_v1",
        question="What stopping rule applies to this investigation?",
        artifact_ids=("artifact_fixture_v1",),
        allowed_checks=("inspect_timestamp_gaps",),
        budgets=SessionBudgets(
            max_rounds=max_rounds,
            max_tool_calls=max_tool_calls,
            max_runtime_seconds=max_runtime_seconds,
            max_sample_rows=max_sample_rows,
            max_output_bytes=max_output_bytes,
        ),
        required_stop_conditions=required_stop_conditions,
        allow_plots=True,
        allow_followup_reports=False,
        known_contract_risks=("Fixture-only investigation.",),
    )


def _request(
    *,
    request_id: str = "request_timestamp_gaps_v1",
    max_gap_hours: int = 2,
    predicted_runtime_seconds: int = 1,
    predicted_sample_rows: int = 48,
    predicted_output_bytes: int = 512,
) -> SessionToolRequest:
    return SessionToolRequest(
        request_id=request_id,
        session_id=_authorization().session_id,
        check_id="inspect_timestamp_gaps",
        artifact_id="artifact_fixture_v1",
        parameters={"max_gap_hours": max_gap_hours},
        finding_ids=(_finding_id(),),
        predicted_runtime_seconds=predicted_runtime_seconds,
        predicted_sample_rows=predicted_sample_rows,
        predicted_output_bytes=predicted_output_bytes,
    )


def _result(
    request: SessionToolRequest,
    *,
    status: SessionToolStatus = SessionToolStatus.OK,
    finding_id: str | None = None,
    measured_values: dict[str, JSONValue] | None = None,
    runtime_seconds: int = 1,
    sample_rows: int = 48,
    output_bytes: int = 512,
) -> SessionToolResult:
    return SessionToolResult(
        request_id=request.request_id,
        session_id=request.session_id,
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        evidence_run_id=f"eda_run_{request.request_id}",
        status=status,
        parameters=request.parameters,
        finding_ids=(finding_id or _finding_id("timestamp_gaps_v1"),),
        measured_values={"gap_count": 0} if measured_values is None else measured_values,
        sampling={"selected_rows": sample_rows},
        coverage={"percent": 1.0},
        warnings=(),
        unresolved_contract_notes=(),
        resource_usage=SessionResourceUsage(
            runtime_seconds=runtime_seconds,
            sample_rows=sample_rows,
            output_bytes=output_bytes,
        ),
    )


def _selected_state(
    authorization: SessionAuthorization | None = None,
    request: SessionToolRequest | None = None,
):
    state = initialize_session(authorization or _authorization())
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    return select_registered_check(state, request or _request())


def _evaluated_state(
    authorization: SessionAuthorization | None = None,
    request: SessionToolRequest | None = None,
    result: SessionToolResult | None = None,
):
    selected_request = request or _request()
    state = _selected_state(authorization, selected_request)
    return record_tool_result(state, result or _result(selected_request))


def _hypothesis() -> SessionHypothesis:
    return SessionHypothesis(
        hypothesis_id="hypothesis_timestamps_complete_v1",
        proposition="The fixture timestamps are complete.",
        status=HypothesisStatus.ACTIVE,
        supporting_finding_ids=(_finding_id("timestamp_gaps_v1"),),
        contradicting_finding_ids=(),
    )


def test_check_signature_is_stable_across_parameter_mapping_order() -> None:
    first = _request()
    second = replace(
        first,
        parameters={"max_gap_hours": 2, "optional": "value"},
    )
    reordered = replace(
        second,
        parameters={"optional": "value", "max_gap_hours": 2},
    )

    assert make_check_signature(second) == make_check_signature(reordered)
    assert make_check_signature(first) != make_check_signature(second)


def test_progress_policy_continues_after_new_evidence() -> None:
    state = _evaluated_state()

    decision = evaluate_session_progress(state)

    assert decision.action is SessionPolicyAction.CONTINUE
    assert decision.reason is None
    assert decision.supporting_finding_ids == (_finding_id("timestamp_gaps_v1"),)
    assert decision.limits_consumed == state.budget_usage
    assert state.phase is InvestigationPhase.EVALUATE_EVIDENCE


@pytest.mark.parametrize(
    ("authorization", "reason"),
    [
        (
            _authorization(
                max_rounds=1,
                max_runtime_seconds=10,
                max_sample_rows=1_000,
            ),
            StopReason.ROUND_BUDGET_EXHAUSTED,
        ),
        (
            _authorization(
                max_rounds=10,
                max_tool_calls=1,
                max_runtime_seconds=10,
                max_sample_rows=1_000,
            ),
            StopReason.TOOL_CALL_BUDGET_EXHAUSTED,
        ),
        (
            _authorization(
                max_rounds=10,
                max_runtime_seconds=1,
                max_sample_rows=1_000,
            ),
            StopReason.RUNTIME_BUDGET_EXHAUSTED,
        ),
        (
            _authorization(
                max_rounds=10,
                max_runtime_seconds=10,
                max_sample_rows=48,
            ),
            StopReason.SAMPLE_BUDGET_EXHAUSTED,
        ),
        (
            _authorization(
                max_rounds=10,
                max_runtime_seconds=10,
                max_sample_rows=1_000,
                max_output_bytes=512,
            ),
            StopReason.OUTPUT_BUDGET_EXHAUSTED,
        ),
    ],
)
def test_progress_policy_stops_on_each_budget_limit(
    authorization: SessionAuthorization,
    reason: StopReason,
) -> None:
    state = _evaluated_state(authorization=authorization)

    decision = evaluate_session_progress(state)

    assert decision.action is SessionPolicyAction.STOP
    assert decision.reason is reason
    assert decision.limits_consumed == state.budget_usage


def _second_result_state() -> tuple[SessionToolResult, InvestigationState]:
    state = _evaluated_state()
    state = continue_session(state)
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, ())
    second_request = _request(request_id="request_timestamp_gaps_v2")
    state = select_registered_check(state, second_request)
    second_result = _result(second_request, finding_id=_finding_id("timestamp_gaps_v2"))
    return second_result, record_tool_result(state, second_result)


def test_progress_policy_stops_repeated_check_signatures() -> None:
    _, state = _second_result_state()

    decision = evaluate_session_progress(state)

    assert decision.action is SessionPolicyAction.STOP
    assert decision.reason is StopReason.REPEATED_CHECK


def test_progress_policy_stops_when_result_makes_no_progress() -> None:
    state = _evaluated_state()
    state = continue_session(state)
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, ())
    request = _request(request_id="request_timestamp_gaps_v2", max_gap_hours=4)
    state = select_registered_check(state, request)
    result = _result(
        request,
        finding_id=_finding_id("timestamp_gaps_v1"),
        measured_values={},
    )
    state = record_tool_result(state, result)

    decision = evaluate_session_progress(state)

    assert decision.action is SessionPolicyAction.STOP
    assert decision.reason is StopReason.NO_PROGRESS


@pytest.mark.parametrize(
    ("phase", "status", "reason"),
    [
        (InvestigationPhase.BLOCKED, SessionToolStatus.BLOCKED, StopReason.BLOCKED_ACTION),
        (InvestigationPhase.BLOCKED, SessionToolStatus.ERROR, StopReason.BLOCKED_ACTION),
        (InvestigationPhase.UNAVAILABLE, SessionToolStatus.UNAVAILABLE, StopReason.MISSING_EVIDENCE),
    ],
)
def test_progress_policy_stops_for_terminal_tool_failures(
    phase: InvestigationPhase,
    status: SessionToolStatus,
    reason: StopReason,
) -> None:
    request = _request()
    state = _selected_state(request=request)
    result = replace(
        _result(request, status=status),
        finding_ids=(),
        measured_values={},
        unresolved_contract_notes=(f"{status.value} fixture result",),
    )
    terminal = record_tool_result(state, result)

    decision = evaluate_session_progress(terminal)

    assert terminal.phase is phase
    assert decision.action is SessionPolicyAction.STOP
    assert decision.reason is reason


def test_progress_policy_routes_approval_required() -> None:
    request = _request()
    state = _selected_state(request=request)
    result = replace(
        _result(request, status=SessionToolStatus.APPROVAL_REQUIRED),
        finding_ids=(),
        measured_values={},
        unresolved_contract_notes=("Human authorization is required.",),
    )
    approval_state = record_tool_result(state, result)

    decision = evaluate_session_progress(approval_state)

    assert decision.action is SessionPolicyAction.APPROVAL_REQUIRED
    assert decision.reason is StopReason.HUMAN_REVIEW_REQUESTED


def test_progress_policy_stops_when_evidence_standard_is_met() -> None:
    state = _evaluated_state()

    decision = evaluate_session_progress(state, evidence_standard_met=True)

    assert decision.action is SessionPolicyAction.STOP
    assert decision.reason is StopReason.EVIDENCE_STANDARD_MET
    assert decision.supporting_finding_ids == (_finding_id("timestamp_gaps_v1"),)


def test_progress_policy_stops_when_no_disconfirming_check_remains() -> None:
    state = record_hypothesis(_evaluated_state(), _hypothesis())

    decision = evaluate_session_progress(
        state,
        remaining_disconfirming_checks=(),
    )

    assert decision.action is SessionPolicyAction.STOP
    assert decision.reason is StopReason.NO_DISCONFIRMING_CHECK
    assert decision.supporting_finding_ids == (_finding_id("timestamp_gaps_v1"),)


def test_stop_decision_converts_to_state_engine_contract() -> None:
    state = _evaluated_state()
    decision = evaluate_session_progress(state, evidence_standard_met=True)

    stop = make_session_stop(decision)

    assert stop.reason is decision.reason
    assert stop.rationale == decision.rationale
    assert stop.supporting_finding_ids == decision.supporting_finding_ids
    assert stop.contradicting_finding_ids == decision.contradicting_finding_ids
    assert stop.unresolved_risks == decision.unresolved_risks
    assert stop.suggested_human_actions == decision.suggested_human_actions


def test_stop_conversion_rejects_continue_decision() -> None:
    decision = evaluate_session_progress(_evaluated_state())

    with pytest.raises(SessionPolicyError, match="only stop decisions"):
        make_session_stop(decision)


def test_progress_policy_does_not_mutate_state() -> None:
    state = _evaluated_state()
    original_payload = state.to_dict()

    evaluate_session_progress(state, evidence_standard_met=True)

    assert state.to_dict() == original_payload


def test_progress_policy_rejects_wrong_phase() -> None:
    state = initialize_session(_authorization())

    with pytest.raises(SessionPolicyError, match="evaluate_evidence"):
        evaluate_session_progress(state)


def test_progress_policy_rejects_unconfigured_stop_reason() -> None:
    authorization = _authorization(
        required_stop_conditions=(StopReason.EVIDENCE_STANDARD_MET,),
    )
    state = _evaluated_state(authorization=authorization)

    with pytest.raises(SessionPolicyError, match="round_budget_exhausted"):
        evaluate_session_progress(
            replace(
                state,
                budget_usage=SessionBudgetUsage(
                    rounds=authorization.budgets.max_rounds,
                    tool_calls=state.budget_usage.tool_calls,
                    runtime_seconds=state.budget_usage.runtime_seconds,
                    sample_rows=state.budget_usage.sample_rows,
                    output_bytes=state.budget_usage.output_bytes,
                ),
            )
        )
