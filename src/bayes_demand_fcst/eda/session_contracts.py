"""Typed, frontend-independent contracts for Level 2 EDA sessions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import re

from .contracts import HumanDisposition, JSONValue, JsonContract


FINDING_ID_PATTERN = re.compile(r"finding_[0-9a-f]{16}")


def _require_nonempty(value: str, field: str) -> None:
    if not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_unique(values: tuple[str, ...], field: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field} cannot contain duplicates")


def _require_finding_ids(finding_ids: tuple[str, ...], *, allow_empty: bool = False) -> None:
    if not allow_empty and not finding_ids:
        raise ValueError("finding_ids cannot be empty")
    if any(FINDING_ID_PATTERN.fullmatch(finding_id) is None for finding_id in finding_ids):
        raise ValueError("finding_ids must contain stable finding identifiers")
    _require_unique(finding_ids, "finding_ids")


class InvestigationPhase(StrEnum):
    INITIALIZE_SESSION = "initialize_session"
    COLLECT_EVIDENCE = "collect_evidence"
    SELECT_CHECK = "select_check"
    EXECUTE_CHECK = "execute_check"
    EVALUATE_EVIDENCE = "evaluate_evidence"
    CONTINUE_SESSION = "continue_session"
    STOPPED = "stopped"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    APPROVAL_REQUIRED = "approval_required"


class SessionToolStatus(StrEnum):
    OK = "ok"
    WARNING = "warning"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    APPROVAL_REQUIRED = "approval_required"
    ERROR = "error"


class StopReason(StrEnum):
    ROUND_BUDGET_EXHAUSTED = "round_budget_exhausted"
    TOOL_CALL_BUDGET_EXHAUSTED = "tool_call_budget_exhausted"
    RUNTIME_BUDGET_EXHAUSTED = "runtime_budget_exhausted"
    SAMPLE_BUDGET_EXHAUSTED = "sample_budget_exhausted"
    OUTPUT_BUDGET_EXHAUSTED = "output_budget_exhausted"
    REPEATED_CHECK = "repeated_check"
    NO_PROGRESS = "no_progress"
    NO_DISCONFIRMING_CHECK = "no_disconfirming_check"
    MISSING_EVIDENCE = "missing_evidence"
    BLOCKED_ACTION = "blocked_action"
    EVIDENCE_STANDARD_MET = "evidence_standard_met"
    HUMAN_REVIEW_REQUESTED = "human_review_requested"


class HypothesisStatus(StrEnum):
    ACTIVE = "active"
    REVISED = "revised"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class SessionBudgets(JsonContract):
    """Finite limits for one bounded investigation session."""

    max_rounds: int
    max_tool_calls: int
    max_runtime_seconds: int
    max_sample_rows: int
    max_output_bytes: int

    def __post_init__(self) -> None:
        limits = (
            ("max_rounds", self.max_rounds),
            ("max_tool_calls", self.max_tool_calls),
            ("max_runtime_seconds", self.max_runtime_seconds),
            ("max_sample_rows", self.max_sample_rows),
            ("max_output_bytes", self.max_output_bytes),
        )
        for field, value in limits:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True, slots=True)
class SessionAuthorization(JsonContract):
    """Immutable human authorization for artifact and tool access."""

    session_id: str
    question: str
    artifact_ids: tuple[str, ...]
    allowed_checks: tuple[str, ...]
    budgets: SessionBudgets
    required_stop_conditions: tuple[StopReason, ...]
    allow_plots: bool
    allow_followup_reports: bool
    known_contract_risks: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.session_id, "session_id")
        _require_nonempty(self.question, "question")
        if not self.artifact_ids:
            raise ValueError("artifact_ids cannot be empty")
        if any(not artifact_id.strip() for artifact_id in self.artifact_ids):
            raise ValueError("artifact_ids cannot contain empty values")
        _require_unique(self.artifact_ids, "artifact_ids")
        if not self.allowed_checks:
            raise ValueError("allowed_checks cannot be empty")
        if any(not check_id.strip() for check_id in self.allowed_checks):
            raise ValueError("allowed_checks cannot contain empty values")
        _require_unique(self.allowed_checks, "allowed_checks")
        if not self.required_stop_conditions:
            raise ValueError("required_stop_conditions cannot be empty")
        if any(not isinstance(reason, StopReason) for reason in self.required_stop_conditions):
            raise TypeError("required_stop_conditions must contain StopReason values")
        stop_values = tuple(reason.value for reason in self.required_stop_conditions)
        _require_unique(stop_values, "required_stop_conditions")
        if any(not risk.strip() for risk in self.known_contract_risks):
            raise ValueError("known_contract_risks cannot contain empty values")

    def authorize_tool_request(self, request: SessionToolRequest) -> None:
        """Reject a request outside this authorization before execution."""
        if request.session_id != self.session_id:
            raise ValueError("tool request session_id does not match authorization")
        if request.artifact_id not in self.artifact_ids:
            raise ValueError("tool request artifact_id is not authorized")
        if request.check_id not in self.allowed_checks:
            raise ValueError("tool request check_id is not authorized")
        if request.predicted_sample_rows > self.budgets.max_sample_rows:
            raise ValueError("tool request exceeds sample-row budget")
        if request.predicted_output_bytes > self.budgets.max_output_bytes:
            raise ValueError("tool request exceeds output-size budget")
        if request.predicted_runtime_seconds > self.budgets.max_runtime_seconds:
            raise ValueError("tool request exceeds runtime budget")


@dataclass(frozen=True, slots=True)
class SessionToolRequest(JsonContract):
    """Typed next-action request bounded by a session authorization."""

    request_id: str
    session_id: str
    check_id: str
    artifact_id: str
    parameters: dict[str, JSONValue]
    finding_ids: tuple[str, ...]
    predicted_runtime_seconds: int
    predicted_sample_rows: int
    predicted_output_bytes: int

    def __post_init__(self) -> None:
        _require_nonempty(self.request_id, "request_id")
        _require_nonempty(self.session_id, "session_id")
        _require_nonempty(self.check_id, "check_id")
        _require_nonempty(self.artifact_id, "artifact_id")
        _require_finding_ids(self.finding_ids)
        predictions = (
            ("predicted_runtime_seconds", self.predicted_runtime_seconds),
            ("predicted_sample_rows", self.predicted_sample_rows),
            ("predicted_output_bytes", self.predicted_output_bytes),
        )
        for field, value in predictions:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SessionResourceUsage(JsonContract):
    """Actual bounded resource use for one tool invocation."""

    runtime_seconds: int
    sample_rows: int
    output_bytes: int

    def __post_init__(self) -> None:
        values = (
            ("runtime_seconds", self.runtime_seconds),
            ("sample_rows", self.sample_rows),
            ("output_bytes", self.output_bytes),
        )
        for field, value in values:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SessionToolResult(JsonContract):
    """Bounded deterministic result from one registered session check."""

    request_id: str
    session_id: str
    check_id: str
    artifact_id: str
    evidence_run_id: str
    status: SessionToolStatus
    parameters: dict[str, JSONValue]
    finding_ids: tuple[str, ...]
    measured_values: dict[str, JSONValue]
    sampling: dict[str, JSONValue]
    coverage: dict[str, JSONValue]
    warnings: tuple[str, ...]
    unresolved_contract_notes: tuple[str, ...]
    resource_usage: SessionResourceUsage

    def __post_init__(self) -> None:
        for value, field in (
            (self.request_id, "request_id"),
            (self.session_id, "session_id"),
            (self.check_id, "check_id"),
            (self.artifact_id, "artifact_id"),
            (self.evidence_run_id, "evidence_run_id"),
        ):
            _require_nonempty(value, field)
        if not isinstance(self.status, SessionToolStatus):
            raise TypeError("status must be a SessionToolStatus")
        requires_findings = self.status in (SessionToolStatus.OK, SessionToolStatus.WARNING)
        _require_finding_ids(self.finding_ids, allow_empty=not requires_findings)
        if any(not warning.strip() for warning in self.warnings):
            raise ValueError("warnings cannot contain empty values")
        if any(not note.strip() for note in self.unresolved_contract_notes):
            raise ValueError("unresolved_contract_notes cannot contain empty values")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SessionHypothesis(JsonContract):
    """A revisable interpretation linked to deterministic finding IDs."""

    hypothesis_id: str
    proposition: str
    status: HypothesisStatus
    supporting_finding_ids: tuple[str, ...]
    contradicting_finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.hypothesis_id, "hypothesis_id")
        _require_nonempty(self.proposition, "proposition")
        if not isinstance(self.status, HypothesisStatus):
            raise TypeError("status must be a HypothesisStatus")
        _require_finding_ids(self.supporting_finding_ids, allow_empty=True)
        _require_finding_ids(self.contradicting_finding_ids, allow_empty=True)
        if not self.supporting_finding_ids and not self.contradicting_finding_ids:
            raise ValueError("a hypothesis must cite supporting or contradicting evidence")


@dataclass(frozen=True, slots=True)
class SessionStop(JsonContract):
    """Explicit stopping rationale and strongest cited evidence."""

    reason: StopReason
    rationale: str
    supporting_finding_ids: tuple[str, ...]
    contradicting_finding_ids: tuple[str, ...]
    unresolved_risks: tuple[str, ...]
    suggested_human_actions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.reason, StopReason):
            raise TypeError("reason must be a StopReason")
        _require_nonempty(self.rationale, "rationale")
        _require_finding_ids(self.supporting_finding_ids, allow_empty=True)
        _require_finding_ids(self.contradicting_finding_ids, allow_empty=True)
        if any(not value.strip() for value in self.unresolved_risks):
            raise ValueError("unresolved_risks cannot contain empty values")
        if any(not value.strip() for value in self.suggested_human_actions):
            raise ValueError("suggested_human_actions cannot contain empty values")


@dataclass(frozen=True, slots=True)
class SessionBudgetUsage(JsonContract):
    """Cumulative resource consumption for an investigation state."""

    rounds: int
    tool_calls: int
    runtime_seconds: int
    sample_rows: int
    output_bytes: int

    def __post_init__(self) -> None:
        values = (
            ("rounds", self.rounds),
            ("tool_calls", self.tool_calls),
            ("runtime_seconds", self.runtime_seconds),
            ("sample_rows", self.sample_rows),
            ("output_bytes", self.output_bytes),
        )
        for field, value in values:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")

    def ensure_within(self, budgets: SessionBudgets) -> None:
        limits = (
            ("rounds", self.rounds, budgets.max_rounds),
            ("tool_calls", self.tool_calls, budgets.max_tool_calls),
            ("runtime_seconds", self.runtime_seconds, budgets.max_runtime_seconds),
            ("sample_rows", self.sample_rows, budgets.max_sample_rows),
            ("output_bytes", self.output_bytes, budgets.max_output_bytes),
        )
        for field, consumed, limit in limits:
            if consumed > limit:
                raise ValueError(f"budget usage exceeds {field} limit")


@dataclass(frozen=True, slots=True)
class InvestigationState(JsonContract):
    """Append-only session snapshot without transition or transport behavior."""

    authorization: SessionAuthorization
    phase: InvestigationPhase
    tool_requests: tuple[SessionToolRequest, ...]
    tool_results: tuple[SessionToolResult, ...]
    finding_ids: tuple[str, ...]
    hypotheses: tuple[SessionHypothesis, ...]
    skipped_check_signatures: tuple[str, ...]
    budget_usage: SessionBudgetUsage
    stop: SessionStop | None = None
    final_summary: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.phase, InvestigationPhase):
            raise TypeError("phase must be an InvestigationPhase")
        self.budget_usage.ensure_within(self.authorization.budgets)
        for request in self.tool_requests:
            self.authorization.authorize_tool_request(request)
        request_ids = tuple(request.request_id for request in self.tool_requests)
        _require_unique(request_ids, "tool request IDs")
        for result in self.tool_results:
            if result.request_id not in request_ids:
                raise ValueError("tool result request_id must reference a session request")
            request = next(item for item in self.tool_requests if item.request_id == result.request_id)
            if result.session_id != request.session_id:
                raise ValueError("tool result session_id does not match its request")
            if result.check_id != request.check_id:
                raise ValueError("tool result check_id does not match its request")
            if result.artifact_id != request.artifact_id:
                raise ValueError("tool result artifact_id does not match its request")
            if result.parameters != request.parameters:
                raise ValueError("tool result parameters do not match its request")
        result_request_ids = tuple(result.request_id for result in self.tool_results)
        _require_unique(result_request_ids, "tool result request IDs")
        _require_finding_ids(self.finding_ids, allow_empty=True)
        result_finding_ids = {
            finding_id for result in self.tool_results for finding_id in result.finding_ids
        }
        if not result_finding_ids.issubset(self.finding_ids):
            raise ValueError("state finding_ids must include all tool result finding IDs")
        hypothesis_ids = tuple(hypothesis.hypothesis_id for hypothesis in self.hypotheses)
        _require_unique(hypothesis_ids, "hypothesis IDs")
        hypothesis_finding_ids = {
            finding_id
            for hypothesis in self.hypotheses
            for finding_id in (
                *hypothesis.supporting_finding_ids,
                *hypothesis.contradicting_finding_ids,
            )
        }
        if not hypothesis_finding_ids.issubset(self.finding_ids):
            raise ValueError("state finding_ids must include all hypothesis finding IDs")
        _require_unique(self.skipped_check_signatures, "skipped_check_signatures")
        if self.stop is None and self.phase is InvestigationPhase.STOPPED:
            raise ValueError("stopped sessions must include a stop contract")
        if self.stop is not None and self.phase is not InvestigationPhase.STOPPED:
            raise ValueError("stop contract is only valid in the stopped phase")
        if self.stop is not None:
            if self.stop.reason not in self.authorization.required_stop_conditions:
                raise ValueError("stop reason must be authorized for the session")
            stop_finding_ids = {
                *self.stop.supporting_finding_ids,
                *self.stop.contradicting_finding_ids,
            }
            if not stop_finding_ids.issubset(self.finding_ids):
                raise ValueError("state finding_ids must include all stop finding IDs")
        if self.final_summary is not None:
            _require_nonempty(self.final_summary, "final_summary")


@dataclass(frozen=True, slots=True)
class SessionFinalReview(JsonContract):
    """Human disposition for a completed Level 2 session proposal."""

    session_id: str
    reviewer: str
    reviewed_at_utc: datetime
    disposition: HumanDisposition
    rationale: str
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.session_id, "session_id")
        _require_nonempty(self.reviewer, "reviewer")
        offset = self.reviewed_at_utc.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            raise ValueError("reviewed_at_utc must be UTC-aware")
        if not isinstance(self.disposition, HumanDisposition):
            raise TypeError("disposition must be a HumanDisposition")
        _require_nonempty(self.rationale, "rationale")
        _require_finding_ids(self.finding_ids, allow_empty=True)
