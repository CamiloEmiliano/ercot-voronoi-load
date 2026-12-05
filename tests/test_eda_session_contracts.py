from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone

import pytest

from bayes_demand_fcst.eda import (
    HumanDisposition,
    HypothesisStatus,
    InvestigationPhase,
    InvestigationState,
    SessionAuthorization,
    SessionBudgetUsage,
    SessionBudgets,
    SessionFinalReview,
    SessionHypothesis,
    SessionResourceUsage,
    SessionStop,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
    StopReason,
    make_finding_id,
)


def _finding_id(analysis_id: str = "timestamp_profile_v1") -> str:
    return make_finding_id("artifact_fixture_v1", analysis_id, {"row_count": 48})


def _authorization() -> SessionAuthorization:
    return SessionAuthorization(
        session_id="eda_session_fixture_v1",
        question="Is the fixture timestamp sequence complete?",
        artifact_ids=("artifact_fixture_v1",),
        allowed_checks=("inspect_timestamp_gaps",),
        budgets=SessionBudgets(
            max_rounds=4,
            max_tool_calls=3,
            max_runtime_seconds=30,
            max_sample_rows=10_000,
            max_output_bytes=100_000,
        ),
        required_stop_conditions=(
            StopReason.ROUND_BUDGET_EXHAUSTED,
            StopReason.EVIDENCE_STANDARD_MET,
        ),
        allow_plots=True,
        allow_followup_reports=False,
        known_contract_risks=("Fixture only; do not generalize to the full corpus.",),
    )


def _request() -> SessionToolRequest:
    return SessionToolRequest(
        request_id="request_timestamp_gaps_v1",
        session_id=_authorization().session_id,
        check_id="inspect_timestamp_gaps",
        artifact_id="artifact_fixture_v1",
        parameters={"max_gap_hours": 2},
        finding_ids=(_finding_id(),),
        predicted_runtime_seconds=2,
        predicted_sample_rows=48,
        predicted_output_bytes=2_000,
    )


def _result() -> SessionToolResult:
    request = _request()
    finding_id = _finding_id("timestamp_gaps_v1")
    return SessionToolResult(
        request_id=request.request_id,
        session_id=request.session_id,
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        evidence_run_id="eda_run_fixture_v1",
        status=SessionToolStatus.OK,
        parameters=request.parameters,
        finding_ids=(finding_id,),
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


def test_session_authorization_serializes_and_is_immutable() -> None:
    authorization = _authorization()

    payload = authorization.to_dict()

    assert payload["required_stop_conditions"] == [
        "round_budget_exhausted",
        "evidence_standard_met",
    ]
    assert payload["budgets"]["max_rounds"] == 4
    with pytest.raises(FrozenInstanceError):
        setattr(authorization, "question", "Changed question")


def test_session_authorization_rejects_invalid_budgets() -> None:
    with pytest.raises(ValueError, match="max_rounds"):
        SessionBudgets(
            max_rounds=0,
            max_tool_calls=3,
            max_runtime_seconds=30,
            max_sample_rows=10_000,
            max_output_bytes=100_000,
        )


def test_session_authorization_rejects_empty_or_duplicate_permissions() -> None:
    with pytest.raises(ValueError, match="artifact_ids"):
        SessionAuthorization(
            session_id="eda_session_invalid_v1",
            question="Invalid authorization",
            artifact_ids=(),
            allowed_checks=("inspect_timestamp_gaps",),
            budgets=_authorization().budgets,
            required_stop_conditions=(StopReason.EVIDENCE_STANDARD_MET,),
            allow_plots=False,
            allow_followup_reports=False,
            known_contract_risks=(),
        )

    with pytest.raises(ValueError, match="duplicates"):
        SessionAuthorization(
            session_id="eda_session_duplicate_v1",
            question="Duplicate authorization",
            artifact_ids=("artifact_fixture_v1",),
            allowed_checks=("inspect_timestamp_gaps", "inspect_timestamp_gaps"),
            budgets=_authorization().budgets,
            required_stop_conditions=(StopReason.EVIDENCE_STANDARD_MET,),
            allow_plots=False,
            allow_followup_reports=False,
            known_contract_risks=(),
        )


def test_tool_request_rejects_non_json_values() -> None:
    with pytest.raises(ValueError, match="NaN or infinity"):
        replace(_request(), parameters={"invalid": float("nan")})


def test_authorization_rejects_unapproved_artifacts_checks_and_resources() -> None:
    authorization = _authorization()
    request = _request()

    authorization.authorize_tool_request(request)

    unapproved_artifact = replace(request, artifact_id="artifact_other_v1")
    with pytest.raises(ValueError, match="artifact_id"):
        authorization.authorize_tool_request(unapproved_artifact)

    unapproved_check = replace(request, check_id="inspect_missingness")
    with pytest.raises(ValueError, match="check_id"):
        authorization.authorize_tool_request(unapproved_check)

    over_budget = replace(request, predicted_sample_rows=10_001)
    with pytest.raises(ValueError, match="sample-row budget"):
        authorization.authorize_tool_request(over_budget)


def test_investigation_state_preserves_typed_append_only_records() -> None:
    authorization = _authorization()
    request = _request()
    result = _result()
    result_finding_id = result.finding_ids[0]
    state = InvestigationState(
        authorization=authorization,
        phase=InvestigationPhase.STOPPED,
        tool_requests=(request,),
        tool_results=(result,),
        finding_ids=(request.finding_ids[0], result_finding_id),
        hypotheses=(
            SessionHypothesis(
                hypothesis_id="hypothesis_timestamp_complete_v1",
                proposition="The fixture timestamps are complete at the expected interval.",
                status=HypothesisStatus.ACTIVE,
                supporting_finding_ids=(result_finding_id,),
                contradicting_finding_ids=(),
            ),
        ),
        skipped_check_signatures=(),
        budget_usage=SessionBudgetUsage(
            rounds=1,
            tool_calls=1,
            runtime_seconds=1,
            sample_rows=48,
            output_bytes=512,
        ),
        stop=SessionStop(
            reason=StopReason.EVIDENCE_STANDARD_MET,
            rationale="The registered gap check found no missing intervals.",
            supporting_finding_ids=(result_finding_id,),
            contradicting_finding_ids=(),
            unresolved_risks=authorization.known_contract_risks,
            suggested_human_actions=("Review whether full-artifact coverage is needed.",),
        ),
        final_summary="The fixture has complete hourly coverage.",
    )

    payload = state.to_dict()

    assert payload["phase"] == "stopped"
    assert payload["tool_results"][0]["status"] == "ok"
    assert payload["stop"]["reason"] == "evidence_standard_met"


def test_investigation_state_rejects_over_budget_usage() -> None:
    with pytest.raises(ValueError, match="tool_calls"):
        InvestigationState(
            authorization=_authorization(),
            phase=InvestigationPhase.EVALUATE_EVIDENCE,
            tool_requests=(),
            tool_results=(),
            finding_ids=(),
            hypotheses=(),
            skipped_check_signatures=(),
            budget_usage=SessionBudgetUsage(
                rounds=1,
                tool_calls=4,
                runtime_seconds=1,
                sample_rows=0,
                output_bytes=0,
            ),
        )


def test_investigation_state_rejects_mismatched_tool_result() -> None:
    request = _request()
    result = _result()

    mismatched_result = replace(result, check_id="different_check")
    with pytest.raises(ValueError, match="check_id"):
        InvestigationState(
            authorization=_authorization(),
            phase=InvestigationPhase.EVALUATE_EVIDENCE,
            tool_requests=(request,),
            tool_results=(mismatched_result,),
            finding_ids=result.finding_ids,
            hypotheses=(),
            skipped_check_signatures=(),
            budget_usage=SessionBudgetUsage(
                rounds=1,
                tool_calls=1,
                runtime_seconds=1,
                sample_rows=48,
                output_bytes=512,
            ),
        )


def test_final_review_requires_utc_and_serializes_disposition() -> None:
    review = SessionFinalReview(
        session_id=_authorization().session_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
        disposition=HumanDisposition.APPROVE,
        rationale="The bounded result is sufficient for the fixture question.",
        finding_ids=(_finding_id("timestamp_gaps_v1"),),
    )

    assert review.to_dict()["disposition"] == "approve"
    assert review.to_dict()["reviewed_at_utc"] == "2026-12-05T12:00:00+00:00"

    with pytest.raises(ValueError, match="UTC-aware"):
        SessionFinalReview(
            session_id=review.session_id,
            reviewer=review.reviewer,
            reviewed_at_utc=datetime(2026, 12, 5, 12, 0),
            disposition=review.disposition,
            rationale=review.rationale,
            finding_ids=review.finding_ids,
        )
