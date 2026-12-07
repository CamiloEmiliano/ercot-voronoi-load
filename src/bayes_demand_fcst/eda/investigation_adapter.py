"""Provider-independent investigation context, actions, and deterministic planning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
import json
from pathlib import Path
from typing import Protocol

from .checks import RegisteredCheck, list_registered_checks, validate_registered_request
from .contracts import CheckRequest, JSONValue, JsonContract
from .profiling import profile_parquet_artifact
from .progress_policy import (
    SessionPolicyAction,
    evaluate_session_progress,
    make_check_signature,
    make_session_stop,
)
from .session_contracts import (
    HypothesisStatus,
    InvestigationPhase,
    InvestigationState,
    SessionAuthorization,
    SessionBudgetUsage,
    SessionBudgets,
    SessionHypothesis,
    SessionToolRequest,
    SessionToolStatus,
    StopReason,
)
from .session_executor import execute_session_check
from .state_engine import (
    begin_evidence_collection,
    complete_evidence_collection,
    continue_session,
    initialize_session,
    record_hypothesis,
    record_tool_result,
    select_registered_check,
    stop_session,
)


DEFAULT_STATE_SLICE_LIMIT_BYTES = 32_768


class InvestigationAdapterError(ValueError):
    """Raised when provider output or planner state violates the adapter boundary."""


class InvestigationActionKind(StrEnum):
    SELECT_CHECK = "select_check"
    STOP = "stop"
    APPROVAL_REQUIRED = "approval_required"


@dataclass(frozen=True, slots=True)
class InvestigationStateSlice(JsonContract):
    """Compact, provider-safe projection of one investigation state."""

    session_id: str
    question: str
    phase: str
    artifact_ids: tuple[str, ...]
    allowed_checks: tuple[dict[str, JSONValue], ...]
    executed_check_signatures: tuple[str, ...]
    latest_check_id: str | None
    latest_status: SessionToolStatus | None
    latest_finding_ids: tuple[str, ...]
    latest_measured_values: dict[str, JSONValue]
    active_hypotheses: tuple[SessionHypothesis, ...]
    budget_usage: SessionBudgetUsage
    remaining_budgets: dict[str, int]
    required_stop_conditions: tuple[StopReason, ...]
    known_contract_risks: tuple[str, ...]
    response_fields: tuple[str, ...]
    guardrails: tuple[str, ...]
    max_bytes: int = DEFAULT_STATE_SLICE_LIMIT_BYTES

    def __post_init__(self) -> None:
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        if not self.question.strip():
            raise ValueError("question cannot be empty")
        if not self.allowed_checks:
            raise ValueError("allowed_checks cannot be empty")
        payload_bytes = len(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        if payload_bytes > self.max_bytes:
            raise InvestigationAdapterError(
                f"state slice exceeds its {self.max_bytes}-byte context bound"
            )


@dataclass(frozen=True, slots=True)
class InvestigationAction(JsonContract):
    """Validated provider-neutral proposal for the next investigation action."""

    action: InvestigationActionKind
    rationale: str
    request: SessionToolRequest | None = None
    hypothesis: SessionHypothesis | None = None
    final_summary: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, InvestigationActionKind):
            raise TypeError("action must be an InvestigationActionKind")
        if not self.rationale.strip():
            raise ValueError("rationale cannot be empty")
        if self.final_summary is not None and not self.final_summary.strip():
            raise ValueError("final_summary cannot be empty when provided")
        if self.action is InvestigationActionKind.SELECT_CHECK:
            if self.request is None:
                raise ValueError("select_check actions require a request")
            if self.final_summary is not None:
                raise ValueError("select_check actions cannot include a final summary")
        else:
            if self.request is not None:
                raise ValueError("stop and approval actions cannot include a request")
        if self.action is InvestigationActionKind.STOP and self.final_summary is None:
            raise ValueError("stop actions require a final summary")
        if self.action is InvestigationActionKind.APPROVAL_REQUIRED and self.final_summary is not None:
            raise ValueError("approval_required actions cannot include a final summary")


class InvestigationPlanner(Protocol):
    """Provider-independent planning boundary for bounded session adapters."""

    def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
        """Return one typed proposal without mutating state or executing tools."""
        ...


def _catalog_entry(check: RegisteredCheck) -> dict[str, JSONValue]:
    return {
        "check_id": check.check_id,
        "purpose": check.purpose,
        "parameters": list(check.parameter_contract),
        "allowed_artifacts": list(check.allowed_artifacts),
        "max_files": check.max_files,
        "max_rows": check.max_rows,
        "can_support": check.can_support,
        "cannot_support": check.cannot_support,
    }


def build_state_slice(
    state: InvestigationState,
    *,
    max_bytes: int = DEFAULT_STATE_SLICE_LIMIT_BYTES,
) -> InvestigationStateSlice:
    """Project an investigation state into a compact provider-safe context."""
    registry = {check.check_id: check for check in list_registered_checks()}
    allowed_checks = tuple(
        _catalog_entry(registry[check_id])
        for check_id in state.authorization.allowed_checks
        if check_id in registry
    )
    latest = state.tool_results[-1] if state.tool_results else None
    budgets = state.authorization.budgets
    usage = state.budget_usage
    return InvestigationStateSlice(
        session_id=state.authorization.session_id,
        question=state.authorization.question,
        phase=state.phase.value,
        artifact_ids=state.authorization.artifact_ids,
        allowed_checks=allowed_checks,
        executed_check_signatures=tuple(
            make_check_signature(request) for request in state.tool_requests
        ),
        latest_check_id=None if latest is None else latest.check_id,
        latest_status=None if latest is None else latest.status,
        latest_finding_ids=state.finding_ids if latest is None else latest.finding_ids,
        latest_measured_values={} if latest is None else latest.measured_values,
        active_hypotheses=tuple(
            hypothesis
            for hypothesis in state.hypotheses
            if hypothesis.status is HypothesisStatus.ACTIVE
        ),
        budget_usage=usage,
        remaining_budgets={
            "rounds": budgets.max_rounds - usage.rounds,
            "tool_calls": budgets.max_tool_calls - usage.tool_calls,
            "runtime_seconds": budgets.max_runtime_seconds - usage.runtime_seconds,
            "sample_rows": budgets.max_sample_rows - usage.sample_rows,
            "output_bytes": budgets.max_output_bytes - usage.output_bytes,
        },
        required_stop_conditions=state.authorization.required_stop_conditions,
        known_contract_risks=state.authorization.known_contract_risks,
        response_fields=(
            "action",
            "rationale",
            "request",
            "hypothesis",
            "final_summary",
        ),
        guardrails=(
            "Select only an allowlisted registered check and artifact.",
            "Cite only finding IDs already present in the state slice.",
            "Do not generate code, paths, shell commands, SQL, network calls, or tool changes.",
            "Do not extend budgets or session authorization.",
            "Treat deterministic evidence as immutable and conclusions as proposals.",
        ),
        max_bytes=max_bytes,
    )


def _require_exact_keys(value: object, expected: set[str], *, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise InvestigationAdapterError(f"{label} must be a JSON object")
    if not all(isinstance(key, str) for key in value):
        raise InvestigationAdapterError(f"{label} keys must be strings")
    actual = set(value)
    if actual != expected:
        raise InvestigationAdapterError(
            f"{label} fields must be exactly {sorted(expected)}, got {sorted(actual)}"
        )
    return value


def _string(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvestigationAdapterError(f"{field} must be a non-empty string")
    return value


def _finding_ids(value: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise InvestigationAdapterError(f"{field} must be a list of strings")
    return tuple(value)


def _json_object(value: object, *, field: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise InvestigationAdapterError(f"{field} must be a JSON object")
    try:
        encoded = json.dumps(value, allow_nan=False)
        parsed = json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise InvestigationAdapterError(f"{field} must contain JSON values") from error
    if not isinstance(parsed, dict):
        raise InvestigationAdapterError(f"{field} must be a JSON object")
    return parsed


def _parse_request(value: object) -> SessionToolRequest:
    payload = _require_exact_keys(
        value,
        {
            "request_id",
            "session_id",
            "check_id",
            "artifact_id",
            "parameters",
            "finding_ids",
            "predicted_runtime_seconds",
            "predicted_sample_rows",
            "predicted_output_bytes",
        },
        label="request",
    )
    predictions: list[int] = []
    for field in (
        "predicted_runtime_seconds",
        "predicted_sample_rows",
        "predicted_output_bytes",
    ):
        raw = payload[field]
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise InvestigationAdapterError(f"request.{field} must be an integer")
        predictions.append(raw)
    return SessionToolRequest(
        request_id=_string(payload["request_id"], field="request.request_id"),
        session_id=_string(payload["session_id"], field="request.session_id"),
        check_id=_string(payload["check_id"], field="request.check_id"),
        artifact_id=_string(payload["artifact_id"], field="request.artifact_id"),
        parameters=_json_object(payload["parameters"], field="request.parameters"),
        finding_ids=_finding_ids(payload["finding_ids"], field="request.finding_ids"),
        predicted_runtime_seconds=predictions[0],
        predicted_sample_rows=predictions[1],
        predicted_output_bytes=predictions[2],
    )


def _parse_hypothesis(value: object) -> SessionHypothesis:
    payload = _require_exact_keys(
        value,
        {
            "hypothesis_id",
            "proposition",
            "status",
            "supporting_finding_ids",
            "contradicting_finding_ids",
        },
        label="hypothesis",
    )
    try:
        status = HypothesisStatus(
            _string(payload["status"], field="hypothesis.status")
        )
    except ValueError as error:
        raise InvestigationAdapterError("hypothesis.status is invalid") from error
    return SessionHypothesis(
        hypothesis_id=_string(payload["hypothesis_id"], field="hypothesis.hypothesis_id"),
        proposition=_string(payload["proposition"], field="hypothesis.proposition"),
        status=status,
        supporting_finding_ids=_finding_ids(
            payload["supporting_finding_ids"],
            field="hypothesis.supporting_finding_ids",
        ),
        contradicting_finding_ids=_finding_ids(
            payload["contradicting_finding_ids"],
            field="hypothesis.contradicting_finding_ids",
        ),
    )


def parse_investigation_action(
    payload: object,
    context: InvestigationStateSlice,
) -> InvestigationAction:
    """Parse strict provider output and validate it against a compact state slice."""
    data = _require_exact_keys(
        payload,
        {"action", "rationale", "request", "hypothesis", "final_summary"},
        label="provider action",
    )
    try:
        action_kind = InvestigationActionKind(
            _string(data["action"], field="action")
        )
    except ValueError as error:
        raise InvestigationAdapterError("action is invalid") from error
    rationale = _string(data["rationale"], field="rationale")
    request = None if data["request"] is None else _parse_request(data["request"])
    hypothesis = (
        None if data["hypothesis"] is None else _parse_hypothesis(data["hypothesis"])
    )
    raw_summary = data["final_summary"]
    if raw_summary is not None:
        final_summary = _string(raw_summary, field="final_summary")
    else:
        final_summary = None
    action = InvestigationAction(
        action=action_kind,
        rationale=rationale,
        request=request,
        hypothesis=hypothesis,
        final_summary=final_summary,
    )
    validate_investigation_action(action, context)
    return action


def validate_investigation_action(
    action: InvestigationAction,
    context: InvestigationStateSlice,
) -> None:
    """Reject adapter output that broadens permissions or cites unavailable evidence."""
    if action.hypothesis is not None:
        if context.phase != "evaluate_evidence":
            raise InvestigationAdapterError(
                "hypotheses require an evaluate_evidence state"
            )
        cited = (*action.hypothesis.supporting_finding_ids, *action.hypothesis.contradicting_finding_ids)
        if not set(cited).issubset(context.latest_finding_ids):
            raise InvestigationAdapterError(
                "hypothesis must cite finding IDs present in the state slice"
            )
    if action.request is None:
        return

    request = action.request
    if request.session_id != context.session_id:
        raise InvestigationAdapterError("request session_id does not match the context")
    if request.artifact_id not in context.artifact_ids:
        raise InvestigationAdapterError("request artifact_id is not authorized")
    allowed_check_ids = {
        check_id
        for item in context.allowed_checks
        if isinstance((check_id := item["check_id"]), str)
    }
    if request.check_id not in allowed_check_ids:
        raise InvestigationAdapterError("request check_id is not authorized")
    if not set(request.finding_ids).issubset(context.latest_finding_ids):
        raise InvestigationAdapterError(
            "request must cite finding IDs present in the state slice"
        )
    if request.predicted_runtime_seconds > context.remaining_budgets["runtime_seconds"]:
        raise InvestigationAdapterError("request predicted runtime exceeds remaining budget")
    if request.predicted_sample_rows > context.remaining_budgets["sample_rows"]:
        raise InvestigationAdapterError("request predicted sample rows exceed remaining budget")
    if request.predicted_output_bytes > context.remaining_budgets["output_bytes"]:
        raise InvestigationAdapterError("request predicted output bytes exceed remaining budget")
    if context.remaining_budgets["tool_calls"] < 1:
        raise InvestigationAdapterError("request exceeds remaining tool-call budget")
    if context.remaining_budgets["rounds"] < 1:
        raise InvestigationAdapterError("request exceeds remaining round budget")
    check_request = CheckRequest(
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        parameters=request.parameters,
        finding_ids=request.finding_ids,
    )
    validate_registered_request(check_request)


class DeterministicInvestigationPlanner:
    """Offline fixed policy that demonstrates the provider-neutral adapter contract."""

    def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
        """Select a fixed fixture-safe sequence from compact state context."""
        completed = set(context.executed_check_signatures)
        artifact_id = "eda_panel_fixture"
        if artifact_id not in context.artifact_ids:
            raise InvestigationAdapterError(
                "deterministic planner requires the eda_panel_fixture artifact"
            )
        if not context.latest_finding_ids:
            raise InvestigationAdapterError("deterministic planner requires initial finding IDs")

        candidates: tuple[
            tuple[str, dict[str, JSONValue], int, int, int, str], ...
        ] = (
            (
                "inspect_timestamp_gaps",
                {"max_gap_hours": 2},
                5,
                48,
                10_000,
                "Inspect the bounded fixture for timestamp gaps and duplicate intervals.",
            ),
            (
                "summarize_load_by_hour",
                {"value_column": "load_mw"},
                5,
                48,
                10_000,
                "Summarize fixture load behavior by UTC hour after timestamp validation.",
            ),
        )
        for check_id, parameters, runtime_seconds, sample_rows, output_bytes, rationale in candidates:
            request = SessionToolRequest(
                request_id=f"request_{len(completed) + 1}_{check_id}",
                session_id=context.session_id,
                check_id=check_id,
                artifact_id=artifact_id,
                parameters=parameters,
                finding_ids=context.latest_finding_ids,
                predicted_runtime_seconds=runtime_seconds,
                predicted_sample_rows=sample_rows,
                predicted_output_bytes=output_bytes,
            )
            signature = make_check_signature(request)
            if signature not in completed:
                allowed_ids = {
                    item["check_id"]
                    for item in context.allowed_checks
                    if isinstance(item["check_id"], str)
                }
                if check_id not in allowed_ids:
                    continue
                hypothesis = None
                if check_id == "summarize_load_by_hour":
                    hypothesis = SessionHypothesis(
                        hypothesis_id="hypothesis_fixture_timestamp_complete_v1",
                        proposition="The fixture has no observed gaps exceeding the configured threshold.",
                        status=HypothesisStatus.ACTIVE,
                        supporting_finding_ids=context.latest_finding_ids,
                        contradicting_finding_ids=(),
                    )
                return InvestigationAction(
                    action=InvestigationActionKind.SELECT_CHECK,
                    rationale=rationale,
                    request=request,
                    hypothesis=hypothesis,
                )

        return InvestigationAction(
            action=InvestigationActionKind.STOP,
            rationale="The fixture plan completed all authorized deterministic checks.",
            final_summary=(
                "The fixture investigation completed timestamp and load-by-hour registered "
                "checks without mutating the source artifact."
            ),
        )


def _fixture_authorization() -> SessionAuthorization:
    return SessionAuthorization(
        session_id="eda_session_fixture_adapter_v1",
        question="How do timestamps and UTC hourly load behave in the fixture?",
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
        known_contract_risks=("Fixture-only conclusions; no inference to the full corpus.",),
    )


def initialize_deterministic_fixture_investigation(
    *,
    project_root: Path,
) -> InvestigationState:
    """Create the shared Level 1 profile-backed fixture state for adapters."""
    profile = profile_parquet_artifact(
        project_root / "tests" / "fixtures" / "eda_panel.parquet",
        artifact_id="eda_panel_fixture",
    )
    state = initialize_session(_fixture_authorization())
    state = begin_evidence_collection(state)
    return complete_evidence_collection(
        state,
        tuple(finding.finding_id for finding in profile.findings),
    )


def run_deterministic_investigation(
    initial: InvestigationState,
    *,
    project_root: Path,
    planner: InvestigationPlanner | None = None,
    checkpoint: Callable[[InvestigationState, str], None] | None = None,
) -> InvestigationState:
    """Resume an offline investigation from an existing bounded state."""
    selected_planner = planner or DeterministicInvestigationPlanner()
    state = initial

    for _ in range(state.authorization.budgets.max_rounds + 1):
        context = build_state_slice(state)
        action = selected_planner.propose(context)
        validate_investigation_action(action, context)
        if action.action is InvestigationActionKind.APPROVAL_REQUIRED:
            if action.hypothesis is not None:
                state = record_hypothesis(state, action.hypothesis)
            state = replace(state, phase=InvestigationPhase.APPROVAL_REQUIRED)
            if checkpoint is not None:
                checkpoint(state, "approval_required")
            return state
        if action.action is InvestigationActionKind.STOP:
            decision = evaluate_session_progress(
                state,
                evidence_standard_met=True,
            )
            if decision.action is not SessionPolicyAction.STOP:
                raise InvestigationAdapterError("stop proposal did not pass the progress policy")
            if action.hypothesis is not None:
                state = record_hypothesis(state, action.hypothesis)
            state = stop_session(state, make_session_stop(decision), action.final_summary or "")
            if checkpoint is not None:
                checkpoint(state, "stop:planned")
            return state
        if action.request is None:
            raise InvestigationAdapterError("select_check action has no request")
        if state.phase.value == "evaluate_evidence":
            state = continue_session(state)
            state = begin_evidence_collection(state)
            state = complete_evidence_collection(state, ())
        state = select_registered_check(state, action.request)
        result = execute_session_check(state, project_root=project_root)
        state = record_tool_result(state, result)
        if action.hypothesis is not None:
            state = record_hypothesis(state, action.hypothesis)
        if checkpoint is not None:
            checkpoint(state, f"result:{result.request_id}")
        decision = evaluate_session_progress(state)
        if decision.action is SessionPolicyAction.STOP:
            state = stop_session(state, make_session_stop(decision), action.rationale)
            if checkpoint is not None:
                checkpoint(state, f"stop:{decision.reason.value if decision.reason else 'unknown'}")
            return state
        if decision.action is SessionPolicyAction.APPROVAL_REQUIRED:
            if checkpoint is not None:
                checkpoint(state, "approval_required")
            return state

    raise InvestigationAdapterError("deterministic fixture planner exceeded its control bound")


def run_deterministic_fixture_investigation(
    *,
    project_root: Path,
    planner: InvestigationPlanner | None = None,
) -> InvestigationState:
    """Run the offline fixture investigation through the existing bounded stages."""
    return run_deterministic_investigation(
        initialize_deterministic_fixture_investigation(project_root=project_root),
        project_root=project_root,
        planner=planner,
    )
