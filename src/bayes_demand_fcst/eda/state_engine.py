"""Pure, provider-independent transitions for Level 2 EDA sessions."""

from __future__ import annotations

from dataclasses import replace
from enum import StrEnum

from .session_contracts import (
    InvestigationPhase,
    InvestigationState,
    SessionAuthorization,
    SessionBudgetUsage,
    SessionHypothesis,
    SessionStop,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
)


class InvalidSessionTransitionError(ValueError):
    """Raised when an action is not legal from the current session state."""


class SessionTransition(StrEnum):
    """Named transition operations supported by the bounded state engine."""

    BEGIN_EVIDENCE_COLLECTION = "begin_evidence_collection"
    COMPLETE_EVIDENCE_COLLECTION = "complete_evidence_collection"
    SELECT_CHECK = "select_check"
    RECORD_TOOL_RESULT = "record_tool_result"
    RECORD_HYPOTHESIS = "record_hypothesis"
    CONTINUE_SESSION = "continue_session"
    STOP_SESSION = "stop_session"


_ALLOWED_SOURCE_PHASES: dict[SessionTransition, frozenset[InvestigationPhase]] = {
    SessionTransition.BEGIN_EVIDENCE_COLLECTION: frozenset(
        (InvestigationPhase.INITIALIZE_SESSION, InvestigationPhase.CONTINUE_SESSION)
    ),
    SessionTransition.COMPLETE_EVIDENCE_COLLECTION: frozenset(
        (InvestigationPhase.COLLECT_EVIDENCE,)
    ),
    SessionTransition.SELECT_CHECK: frozenset((InvestigationPhase.SELECT_CHECK,)),
    SessionTransition.RECORD_TOOL_RESULT: frozenset((InvestigationPhase.EXECUTE_CHECK,)),
    SessionTransition.RECORD_HYPOTHESIS: frozenset((InvestigationPhase.EVALUATE_EVIDENCE,)),
    SessionTransition.CONTINUE_SESSION: frozenset((InvestigationPhase.EVALUATE_EVIDENCE,)),
    SessionTransition.STOP_SESSION: frozenset(
        (
            InvestigationPhase.COLLECT_EVIDENCE,
            InvestigationPhase.SELECT_CHECK,
            InvestigationPhase.EVALUATE_EVIDENCE,
            InvestigationPhase.CONTINUE_SESSION,
            InvestigationPhase.BLOCKED,
            InvestigationPhase.UNAVAILABLE,
        )
    ),
}

_TERMINAL_PHASES = frozenset(
    (
        InvestigationPhase.STOPPED,
        InvestigationPhase.APPROVAL_REQUIRED,
    )
)


def _require_phase(state: InvestigationState, transition: SessionTransition) -> None:
    allowed = _ALLOWED_SOURCE_PHASES[transition]
    if state.phase not in allowed:
        allowed_names = ", ".join(sorted(phase.value for phase in allowed))
        raise InvalidSessionTransitionError(
            f"{transition.value} is not allowed from {state.phase.value}; expected {allowed_names}"
        )
    if state.phase in _TERMINAL_PHASES:
        raise InvalidSessionTransitionError("terminal session states cannot transition")


def _append_unique(existing: tuple[str, ...], additions: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*existing, *additions)))


def initialize_session(authorization: SessionAuthorization) -> InvestigationState:
    """Create an immutable session in the initialization phase."""
    return InvestigationState(
        authorization=authorization,
        phase=InvestigationPhase.INITIALIZE_SESSION,
        tool_requests=(),
        tool_results=(),
        finding_ids=(),
        hypotheses=(),
        skipped_check_signatures=(),
        budget_usage=SessionBudgetUsage(
            rounds=0,
            tool_calls=0,
            runtime_seconds=0,
            sample_rows=0,
            output_bytes=0,
        ),
    )


def begin_evidence_collection(state: InvestigationState) -> InvestigationState:
    """Enter evidence collection for the initial or subsequent round."""
    transition = SessionTransition.BEGIN_EVIDENCE_COLLECTION
    _require_phase(state, transition)
    return replace(state, phase=InvestigationPhase.COLLECT_EVIDENCE)


def complete_evidence_collection(
    state: InvestigationState,
    finding_ids: tuple[str, ...],
) -> InvestigationState:
    """Append initial or newly collected evidence, then enter selection."""
    transition = SessionTransition.COMPLETE_EVIDENCE_COLLECTION
    _require_phase(state, transition)
    return replace(
        state,
        phase=InvestigationPhase.SELECT_CHECK,
        finding_ids=_append_unique(state.finding_ids, finding_ids),
    )


def select_registered_check(
    state: InvestigationState,
    request: SessionToolRequest,
) -> InvestigationState:
    """Authorize and append one check request, consuming one round."""
    transition = SessionTransition.SELECT_CHECK
    _require_phase(state, transition)
    state.authorization.authorize_tool_request(request)
    if not set(request.finding_ids).issubset(state.finding_ids):
        raise InvalidSessionTransitionError(
            "tool request finding_ids must already exist in session evidence"
        )

    usage = state.budget_usage
    budgets = state.authorization.budgets
    next_usage = SessionBudgetUsage(
        rounds=usage.rounds + 1,
        tool_calls=usage.tool_calls,
        runtime_seconds=usage.runtime_seconds,
        sample_rows=usage.sample_rows,
        output_bytes=usage.output_bytes,
    )
    if next_usage.rounds > budgets.max_rounds:
        raise InvalidSessionTransitionError("selecting a check would exceed the round budget")
    if usage.tool_calls + 1 > budgets.max_tool_calls:
        raise InvalidSessionTransitionError("selecting a check would exceed the tool-call budget")
    if usage.runtime_seconds + request.predicted_runtime_seconds > budgets.max_runtime_seconds:
        raise InvalidSessionTransitionError("selecting a check would exceed the runtime budget")
    if usage.sample_rows + request.predicted_sample_rows > budgets.max_sample_rows:
        raise InvalidSessionTransitionError("selecting a check would exceed the sample-row budget")
    if usage.output_bytes + request.predicted_output_bytes > budgets.max_output_bytes:
        raise InvalidSessionTransitionError("selecting a check would exceed the output-size budget")

    return replace(
        state,
        phase=InvestigationPhase.EXECUTE_CHECK,
        tool_requests=(*state.tool_requests, request),
        budget_usage=next_usage,
    )


def record_tool_result(
    state: InvestigationState,
    result: SessionToolResult,
) -> InvestigationState:
    """Append one deterministic result and route by its typed status."""
    transition = SessionTransition.RECORD_TOOL_RESULT
    _require_phase(state, transition)
    if not state.tool_requests or state.tool_requests[-1].request_id != result.request_id:
        raise InvalidSessionTransitionError(
            "tool result must resolve the currently executing request"
        )

    usage = state.budget_usage
    resource_usage = result.resource_usage
    next_usage = SessionBudgetUsage(
        rounds=usage.rounds,
        tool_calls=usage.tool_calls + 1,
        runtime_seconds=usage.runtime_seconds + resource_usage.runtime_seconds,
        sample_rows=usage.sample_rows + resource_usage.sample_rows,
        output_bytes=usage.output_bytes + resource_usage.output_bytes,
    )
    next_phase = {
        SessionToolStatus.OK: InvestigationPhase.EVALUATE_EVIDENCE,
        SessionToolStatus.WARNING: InvestigationPhase.EVALUATE_EVIDENCE,
        SessionToolStatus.BLOCKED: InvestigationPhase.BLOCKED,
        SessionToolStatus.ERROR: InvestigationPhase.BLOCKED,
        SessionToolStatus.UNAVAILABLE: InvestigationPhase.UNAVAILABLE,
        SessionToolStatus.APPROVAL_REQUIRED: InvestigationPhase.APPROVAL_REQUIRED,
    }[result.status]

    return replace(
        state,
        phase=next_phase,
        tool_results=(*state.tool_results, result),
        finding_ids=_append_unique(state.finding_ids, result.finding_ids),
        budget_usage=next_usage,
    )


def record_hypothesis(
    state: InvestigationState,
    hypothesis: SessionHypothesis,
) -> InvestigationState:
    """Append a typed hypothesis during evidence evaluation."""
    transition = SessionTransition.RECORD_HYPOTHESIS
    _require_phase(state, transition)
    if not set(
        (*hypothesis.supporting_finding_ids, *hypothesis.contradicting_finding_ids)
    ).issubset(state.finding_ids):
        raise InvalidSessionTransitionError(
            "hypothesis finding_ids must already exist in session evidence"
        )
    return replace(state, hypotheses=(*state.hypotheses, hypothesis))


def continue_session(state: InvestigationState) -> InvestigationState:
    """Mark a successful evaluation as ready for another bounded round."""
    transition = SessionTransition.CONTINUE_SESSION
    _require_phase(state, transition)
    return replace(state, phase=InvestigationPhase.CONTINUE_SESSION)


def stop_session(
    state: InvestigationState,
    stop: SessionStop,
    final_summary: str,
) -> InvestigationState:
    """End investigation execution with an explicit human-review proposal."""
    transition = SessionTransition.STOP_SESSION
    _require_phase(state, transition)
    if not set((*stop.supporting_finding_ids, *stop.contradicting_finding_ids)).issubset(
        state.finding_ids
    ):
        raise InvalidSessionTransitionError(
            "stop finding_ids must already exist in session evidence"
        )
    return replace(
        state,
        phase=InvestigationPhase.STOPPED,
        stop=stop,
        final_summary=final_summary,
    )
