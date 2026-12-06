"""Deterministic stopping and progress decisions for Level 2 EDA sessions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json

from .session_contracts import (
    HypothesisStatus,
    InvestigationPhase,
    InvestigationState,
    SessionBudgetUsage,
    SessionStop,
    SessionToolRequest,
    SessionToolStatus,
    StopReason,
)
from .contracts import JsonContract


class SessionPolicyAction(StrEnum):
    CONTINUE = "continue"
    STOP = "stop"
    APPROVAL_REQUIRED = "approval_required"


class SessionPolicyError(ValueError):
    """Raised when policy cannot make a safe, authorized decision."""


@dataclass(frozen=True, slots=True)
class SessionProgressDecision(JsonContract):
    """A deterministic recommendation for the state engine after a result."""

    action: SessionPolicyAction
    reason: StopReason | None
    rationale: str
    supporting_finding_ids: tuple[str, ...]
    contradicting_finding_ids: tuple[str, ...]
    limits_consumed: SessionBudgetUsage
    unresolved_risks: tuple[str, ...]
    suggested_human_actions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.action, SessionPolicyAction):
            raise TypeError("action must be a SessionPolicyAction")
        if not self.rationale.strip():
            raise ValueError("rationale cannot be empty")
        if self.action is SessionPolicyAction.CONTINUE:
            if self.reason is not None:
                raise ValueError("continue decisions cannot include a stop reason")
        elif not isinstance(self.reason, StopReason):
            raise ValueError("stop and approval decisions require a StopReason")
        if self.supporting_finding_ids and any(
            not finding_id.startswith("finding_") for finding_id in self.supporting_finding_ids
        ):
            raise ValueError("supporting_finding_ids must contain finding identifiers")
        if self.contradicting_finding_ids and any(
            not finding_id.startswith("finding_")
            for finding_id in self.contradicting_finding_ids
        ):
            raise ValueError("contradicting_finding_ids must contain finding identifiers")
        if len(set(self.supporting_finding_ids)) != len(self.supporting_finding_ids):
            raise ValueError("supporting_finding_ids cannot contain duplicates")
        if len(set(self.contradicting_finding_ids)) != len(self.contradicting_finding_ids):
            raise ValueError("contradicting_finding_ids cannot contain duplicates")


def make_check_signature(request: SessionToolRequest) -> str:
    """Return a stable semantic signature for repeated-check detection."""
    canonical = json.dumps(
        {
            "check_id": request.check_id,
            "artifact_id": request.artifact_id,
            "parameters": request.parameters,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return f"check_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def make_session_stop(decision: SessionProgressDecision) -> SessionStop:
    """Convert a stopping decision into the state engine's stop contract."""
    if decision.action is not SessionPolicyAction.STOP or decision.reason is None:
        raise SessionPolicyError("only stop decisions can produce SessionStop contracts")
    return SessionStop(
        reason=decision.reason,
        rationale=decision.rationale,
        supporting_finding_ids=decision.supporting_finding_ids,
        contradicting_finding_ids=decision.contradicting_finding_ids,
        unresolved_risks=decision.unresolved_risks,
        suggested_human_actions=decision.suggested_human_actions,
    )


def _unique(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _hypothesis_evidence(state: InvestigationState) -> tuple[tuple[str, ...], tuple[str, ...]]:
    active = tuple(
        hypothesis
        for hypothesis in state.hypotheses
        if hypothesis.status is not HypothesisStatus.REJECTED
    )
    supporting = _unique(
        tuple(
            finding_id
            for hypothesis in active
            for finding_id in hypothesis.supporting_finding_ids
        )
    )
    contradicting = _unique(
        tuple(
            finding_id
            for hypothesis in active
            for finding_id in hypothesis.contradicting_finding_ids
        )
    )
    return supporting, contradicting


def _latest_evidence(state: InvestigationState) -> tuple[str, ...]:
    if not state.tool_results:
        return ()
    return state.tool_results[-1].finding_ids


def _decision(
    state: InvestigationState,
    *,
    action: SessionPolicyAction,
    reason: StopReason | None,
    rationale: str,
) -> SessionProgressDecision:
    if reason is not None and reason not in state.authorization.required_stop_conditions:
        raise SessionPolicyError(
            f"session authorization does not permit required stop condition {reason.value!r}"
        )
    hypothesis_support, hypothesis_contradiction = _hypothesis_evidence(state)
    supporting = _unique((*_latest_evidence(state), *hypothesis_support))
    contradicting = hypothesis_contradiction
    suggested_human_actions = (
        ("Review the stopping rationale and decide whether a new session is warranted.",)
        if action is not SessionPolicyAction.CONTINUE
        else ()
    )
    return SessionProgressDecision(
        action=action,
        reason=reason,
        rationale=rationale,
        supporting_finding_ids=supporting,
        contradicting_finding_ids=contradicting,
        limits_consumed=state.budget_usage,
        unresolved_risks=state.authorization.known_contract_risks,
        suggested_human_actions=suggested_human_actions,
    )


def _first_exhausted_budget(state: InvestigationState) -> tuple[StopReason, str] | None:
    usage = state.budget_usage
    budgets = state.authorization.budgets
    exhausted = (
        (usage.rounds >= budgets.max_rounds, StopReason.ROUND_BUDGET_EXHAUSTED),
        (usage.tool_calls >= budgets.max_tool_calls, StopReason.TOOL_CALL_BUDGET_EXHAUSTED),
        (usage.runtime_seconds >= budgets.max_runtime_seconds, StopReason.RUNTIME_BUDGET_EXHAUSTED),
        (usage.sample_rows >= budgets.max_sample_rows, StopReason.SAMPLE_BUDGET_EXHAUSTED),
        (usage.output_bytes >= budgets.max_output_bytes, StopReason.OUTPUT_BUDGET_EXHAUSTED),
    )
    for reached, reason in exhausted:
        if reached:
            return reason, f"The session reached its authorized {reason.value} limit."
    return None


def _is_repeated_check(state: InvestigationState) -> bool:
    if not state.tool_requests:
        return False
    signatures = tuple(make_check_signature(request) for request in state.tool_requests)
    return signatures[-1] in (*signatures[:-1], *state.skipped_check_signatures)


def _latest_result_has_no_progress(state: InvestigationState) -> bool:
    if not state.tool_results:
        return True
    latest = state.tool_results[-1]
    if latest.status not in (SessionToolStatus.OK, SessionToolStatus.WARNING):
        return False
    previous_finding_ids = {
        finding_id
        for result in state.tool_results[:-1]
        for finding_id in result.finding_ids
    }
    novel_finding_ids = set(latest.finding_ids) - previous_finding_ids
    return not latest.measured_values or not novel_finding_ids


def evaluate_session_progress(
    state: InvestigationState,
    *,
    evidence_standard_met: bool = False,
    remaining_disconfirming_checks: tuple[str, ...] | None = None,
    approval_requested: bool = False,
) -> SessionProgressDecision:
    """Evaluate the bounded session without changing its immutable state."""
    if state.phase is InvestigationPhase.APPROVAL_REQUIRED or approval_requested:
        return _decision(
            state,
            action=SessionPolicyAction.APPROVAL_REQUIRED,
            reason=StopReason.HUMAN_REVIEW_REQUESTED,
            rationale="Execution reached an approval boundary that is not covered by the session.",
        )
    if state.phase is InvestigationPhase.BLOCKED:
        return _decision(
            state,
            action=SessionPolicyAction.STOP,
            reason=StopReason.BLOCKED_ACTION,
            rationale="The registered check returned blocked or error and no fallback is permitted.",
        )
    if state.phase is InvestigationPhase.UNAVAILABLE:
        return _decision(
            state,
            action=SessionPolicyAction.STOP,
            reason=StopReason.MISSING_EVIDENCE,
            rationale="A required dependency or evidence artifact is unavailable.",
        )
    if state.phase is not InvestigationPhase.EVALUATE_EVIDENCE:
        raise SessionPolicyError(
            "progress policy requires evaluate_evidence or a terminal tool-result phase"
        )

    exhausted = _first_exhausted_budget(state)
    if exhausted is not None:
        reason, rationale = exhausted
        return _decision(
            state,
            action=SessionPolicyAction.STOP,
            reason=reason,
            rationale=rationale,
        )
    if _is_repeated_check(state):
        return _decision(
            state,
            action=SessionPolicyAction.STOP,
            reason=StopReason.REPEATED_CHECK,
            rationale="The latest check signature was already executed or explicitly skipped.",
        )
    if _latest_result_has_no_progress(state):
        return _decision(
            state,
            action=SessionPolicyAction.STOP,
            reason=StopReason.NO_PROGRESS,
            rationale="The latest result produced no new deterministic evidence or measured values.",
        )
    if evidence_standard_met:
        return _decision(
            state,
            action=SessionPolicyAction.STOP,
            reason=StopReason.EVIDENCE_STANDARD_MET,
            rationale="The session reached its configured evidence standard.",
        )
    if remaining_disconfirming_checks is not None and not remaining_disconfirming_checks:
        active_hypotheses = tuple(
            hypothesis
            for hypothesis in state.hypotheses
            if hypothesis.status is not HypothesisStatus.REJECTED
        )
        if active_hypotheses:
            return _decision(
                state,
                action=SessionPolicyAction.STOP,
                reason=StopReason.NO_DISCONFIRMING_CHECK,
                rationale="No remaining registered check can disconfirm the active hypothesis.",
            )
    return _decision(
        state,
        action=SessionPolicyAction.CONTINUE,
        reason=None,
        rationale="The session produced new evidence and remains within all authorized bounds.",
    )
