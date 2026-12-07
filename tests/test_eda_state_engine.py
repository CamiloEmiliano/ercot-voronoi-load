from __future__ import annotations

from dataclasses import replace

import pytest

from bayes_demand_fcst.eda import (
    HypothesisStatus,
    InvalidSessionTransitionError,
    InvestigationPhase,
    SessionAuthorization,
    SessionBudgets,
    SessionHypothesis,
    SessionResourceUsage,
    SessionStop,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
    StopReason,
    begin_evidence_collection,
    complete_evidence_collection,
    continue_session,
    initialize_session,
    make_finding_id,
    record_hypothesis,
    record_tool_result,
    select_registered_check,
    stop_session,
)


def _finding_id(analysis_id: str = "timestamp_profile_v1") -> str:
    return make_finding_id("artifact_fixture_v1", analysis_id, {"row_count": 48})


def _authorization(*, max_rounds: int = 3, max_tool_calls: int = 3) -> SessionAuthorization:
    return SessionAuthorization(
        session_id="eda_session_fixture_v1",
        question="Is the fixture timestamp sequence complete?",
        artifact_ids=("artifact_fixture_v1",),
        allowed_checks=("inspect_timestamp_gaps",),
        budgets=SessionBudgets(
            max_rounds=max_rounds,
            max_tool_calls=max_tool_calls,
            max_runtime_seconds=30,
            max_sample_rows=10_000,
            max_output_bytes=100_000,
        ),
        required_stop_conditions=(
            StopReason.ROUND_BUDGET_EXHAUSTED,
            StopReason.TOOL_CALL_BUDGET_EXHAUSTED,
            StopReason.EVIDENCE_STANDARD_MET,
        ),
        allow_plots=True,
        allow_followup_reports=False,
        known_contract_risks=("Fixture only; do not generalize to the full corpus.",),
    )


def _request(*, request_id: str = "request_timestamp_gaps_v1") -> SessionToolRequest:
    return SessionToolRequest(
        request_id=request_id,
        session_id=_authorization().session_id,
        check_id="inspect_timestamp_gaps",
        artifact_id="artifact_fixture_v1",
        parameters={"max_gap_hours": 2},
        finding_ids=(_finding_id(),),
        predicted_runtime_seconds=2,
        predicted_sample_rows=48,
        predicted_output_bytes=2_000,
    )


def _result(
    request: SessionToolRequest,
    *,
    status: SessionToolStatus = SessionToolStatus.OK,
) -> SessionToolResult:
    return SessionToolResult(
        request_id=request.request_id,
        session_id=request.session_id,
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        evidence_run_id="eda_run_fixture_v1",
        status=status,
        parameters=request.parameters,
        finding_ids=(_finding_id("timestamp_gaps_v1"),),
        measured_values={"gap_count": 0},
        sampling={"available_rows": 48, "selected_rows": 48},
        coverage={"column": "timestamp_utc", "percent": 1.0},
        warnings=(),
        unresolved_contract_notes=(),
        resource_usage=SessionResourceUsage(
            runtime_seconds=1,
            sample_rows=48,
            output_bytes=512,
        ),
    )


def _evaluated_state(authorization: SessionAuthorization | None = None):
    state = initialize_session(authorization or _authorization())
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    state = select_registered_check(state, _request())
    return record_tool_result(state, _result(_request()))


def test_state_engine_completes_one_round_without_mutating_prior_state() -> None:
    initial = initialize_session(_authorization())
    collecting = begin_evidence_collection(initial)
    selecting = complete_evidence_collection(collecting, (_finding_id(),))
    executing = select_registered_check(selecting, _request())
    evaluated = record_tool_result(executing, _result(_request()))

    assert initial.phase is InvestigationPhase.INITIALIZE_SESSION
    assert initial.tool_requests == ()
    assert collecting.phase is InvestigationPhase.COLLECT_EVIDENCE
    assert selecting.phase is InvestigationPhase.SELECT_CHECK
    assert selecting.tool_requests == ()
    assert executing.phase is InvestigationPhase.EXECUTE_CHECK
    assert executing.tool_requests == (_request(),)
    assert evaluated.phase is InvestigationPhase.EVALUATE_EVIDENCE
    assert evaluated.tool_results == (_result(_request()),)
    assert evaluated.finding_ids == (_finding_id(), _finding_id("timestamp_gaps_v1"))
    assert evaluated.budget_usage.rounds == 1
    assert evaluated.budget_usage.tool_calls == 1


def test_invalid_phase_transition_fails_closed() -> None:
    state = initialize_session(_authorization())

    with pytest.raises(InvalidSessionTransitionError, match="not allowed"):
        select_registered_check(state, _request())

    assert state.phase is InvestigationPhase.INITIALIZE_SESSION
    assert state.tool_requests == ()


def test_check_selection_requires_authorized_evidence_citations() -> None:
    state = begin_evidence_collection(initialize_session(_authorization()))
    state = complete_evidence_collection(state, (_finding_id(),))
    request = replace(_request(), finding_ids=(_finding_id("uncited_evidence_v1"),))

    with pytest.raises(InvalidSessionTransitionError, match="finding_ids"):
        select_registered_check(state, request)


def test_check_selection_rejects_unapproved_check() -> None:
    state = begin_evidence_collection(initialize_session(_authorization()))
    state = complete_evidence_collection(state, (_finding_id(),))

    with pytest.raises(ValueError, match="not authorized"):
        select_registered_check(state, replace(_request(), check_id="arbitrary_python"))


def test_check_selection_rejects_cumulative_predicted_budget_overrun() -> None:
    state = initialize_session(_authorization(max_rounds=2))
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    over_budget_request = replace(_request(), predicted_runtime_seconds=31)

    with pytest.raises(ValueError, match="runtime budget"):
        select_registered_check(state, over_budget_request)


def test_second_round_cannot_exceed_tool_call_budget() -> None:
    authorization = _authorization(max_rounds=2, max_tool_calls=1)
    evaluated = _evaluated_state(authorization)
    collecting_again = begin_evidence_collection(continue_session(evaluated))
    selecting_again = complete_evidence_collection(collecting_again, ())

    with pytest.raises(InvalidSessionTransitionError, match="tool-call budget"):
        select_registered_check(selecting_again, _request(request_id="request_second_v1"))


def test_result_must_resolve_the_current_request() -> None:
    state = initialize_session(_authorization())
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    state = select_registered_check(state, _request())

    with pytest.raises(InvalidSessionTransitionError, match="currently executing"):
        record_tool_result(state, _result(_request(request_id="request_other_v1")))


@pytest.mark.parametrize(
    ("status", "phase"),
    [
        (SessionToolStatus.OK, InvestigationPhase.EVALUATE_EVIDENCE),
        (SessionToolStatus.WARNING, InvestigationPhase.EVALUATE_EVIDENCE),
        (SessionToolStatus.BLOCKED, InvestigationPhase.BLOCKED),
        (SessionToolStatus.ERROR, InvestigationPhase.BLOCKED),
        (SessionToolStatus.UNAVAILABLE, InvestigationPhase.UNAVAILABLE),
        (SessionToolStatus.APPROVAL_REQUIRED, InvestigationPhase.APPROVAL_REQUIRED),
    ],
)
def test_tool_status_routes_to_the_typed_next_phase(
    status: SessionToolStatus,
    phase: InvestigationPhase,
) -> None:
    state = initialize_session(_authorization())
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    state = select_registered_check(state, _request())

    next_state = record_tool_result(state, _result(_request(), status=status))

    assert next_state.phase is phase
    assert len(next_state.tool_results) == 1


def test_hypothesis_is_appended_and_cannot_be_overwritten() -> None:
    evaluated = _evaluated_state()
    hypothesis = SessionHypothesis(
        hypothesis_id="hypothesis_complete_v1",
        proposition="The fixture timestamps are complete.",
        status=HypothesisStatus.ACTIVE,
        supporting_finding_ids=(_finding_id("timestamp_gaps_v1"),),
        contradicting_finding_ids=(),
    )

    with_hypothesis = record_hypothesis(evaluated, hypothesis)

    assert evaluated.hypotheses == ()
    assert with_hypothesis.hypotheses == (hypothesis,)
    with pytest.raises(ValueError, match="hypothesis IDs"):
        record_hypothesis(with_hypothesis, hypothesis)


def test_stop_session_preserves_authorized_evidence_and_summary() -> None:
    evaluated = _evaluated_state()
    finding_id = _finding_id("timestamp_gaps_v1")
    stop = SessionStop(
        reason=StopReason.EVIDENCE_STANDARD_MET,
        rationale="The registered gap check found no missing intervals.",
        supporting_finding_ids=(finding_id,),
        contradicting_finding_ids=(),
        unresolved_risks=evaluated.authorization.known_contract_risks,
        suggested_human_actions=("Review whether full-artifact coverage is needed.",),
    )

    stopped = stop_session(evaluated, stop, "The fixture sequence is complete.")

    assert stopped.phase is InvestigationPhase.STOPPED
    assert stopped.stop == stop
    assert stopped.final_summary == "The fixture sequence is complete."
    with pytest.raises(InvalidSessionTransitionError, match="not allowed"):
        continue_session(stopped)


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (SessionToolStatus.BLOCKED, StopReason.BLOCKED_ACTION),
        (SessionToolStatus.UNAVAILABLE, StopReason.MISSING_EVIDENCE),
    ],
)
def test_policy_stop_is_legal_from_terminal_tool_failure_phase(
    status: SessionToolStatus,
    reason: StopReason,
) -> None:
    authorization = replace(
        _authorization(),
        required_stop_conditions=(*_authorization().required_stop_conditions, reason),
    )
    state = initialize_session(authorization)
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(state, (_finding_id(),))
    state = select_registered_check(state, _request())
    result = replace(
        _result(_request(), status=status),
        finding_ids=(),
        measured_values={},
        unresolved_contract_notes=(f"{status.value} fixture result",),
    )
    state = record_tool_result(state, result)
    stop = SessionStop(
        reason=reason,
        rationale=f"The check ended with {status.value}.",
        supporting_finding_ids=(),
        contradicting_finding_ids=(),
        unresolved_risks=authorization.known_contract_risks,
        suggested_human_actions=("Review the failed check.",),
    )

    stopped = stop_session(state, stop, "The investigation stopped after a tool failure.")

    assert stopped.phase is InvestigationPhase.STOPPED
    assert stopped.stop == stop
