"""Restart-safe typed service for Level 2 investigation sessions."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator, cast

from .checks import validate_registered_request
from .contracts import CheckRequest, HumanDisposition, JSONValue
from .investigation_adapter import (
    InvestigationAdapterError,
    InvestigationPlanner,
    initialize_deterministic_fixture_investigation,
    run_deterministic_investigation,
)
from .langgraph_adapter import invoke_langgraph_investigation
from .progress_policy import (
    SessionPolicyAction,
    evaluate_session_progress,
    make_session_stop,
)
from .session_contracts import (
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
)
from .session_executor import execute_session_check
from .state_engine import record_tool_result, select_registered_check, stop_session


SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
SESSION_SCHEMA_VERSION = 1


class SessionServiceError(RuntimeError):
    """Base error for Level 2 session service operations."""


class SessionConflictError(SessionServiceError):
    """Raised when a stale revision attempts to update a session."""


class SessionRevisionError(SessionServiceError):
    """Raised when persisted session history is inconsistent or incomplete."""


class SessionAdapter(StrEnum):
    DETERMINISTIC = "deterministic"
    LANGGRAPH = "langgraph"


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """One recoverable, versioned investigation snapshot."""

    state: InvestigationState
    revision: int
    state_digest: str
    review: SessionFinalReview | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "revision": self.revision,
            "state_digest": self.state_digest,
            "state": self.state.to_dict(),
            "review": None if self.review is None else self.review.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """Append-only service audit event containing the full recoverable state."""

    revision: int
    operation: str
    previous_digest: str | None
    state_digest: str
    state: InvestigationState
    review: SessionFinalReview | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "schema_version": SESSION_SCHEMA_VERSION,
            "revision": self.revision,
            "operation": self.operation,
            "previous_digest": self.previous_digest,
            "state_digest": self.state_digest,
            "state": self.state.to_dict(),
            "review": None if self.review is None else self.review.to_dict(),
        }


def _expect_object(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise SessionRevisionError(f"{label} must be an object with string keys")
    return value


def _expect_keys(value: dict[str, object], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise SessionRevisionError(
            f"{label} fields must be exactly {sorted(expected)}, got {sorted(actual)}"
        )


def _expect_str(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise SessionRevisionError(f"{field} must be a string")
    return value


def _expect_bool(value: object, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise SessionRevisionError(f"{field} must be a boolean")
    return value


def _expect_int(value: object, *, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise SessionRevisionError(f"{field} must be an integer")
    return value


def _expect_str_tuple(value: object, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise SessionRevisionError(f"{field} must be a list of strings")
    return tuple(value)


def _expect_json_dict(value: object, *, field: str) -> dict[str, JSONValue]:
    payload = _expect_object(value, label=field)
    try:
        encoded = json.dumps(payload, allow_nan=False)
        parsed = json.loads(encoded)
    except (TypeError, ValueError) as error:
        raise SessionRevisionError(f"{field} must contain JSON values") from error
    if not isinstance(parsed, dict):
        raise SessionRevisionError(f"{field} must be a JSON object")
    return parsed


def _enum(value: object, enum_type: type, *, field: str):
    raw = _expect_str(value, field=field)
    try:
        return enum_type(raw)
    except ValueError as error:
        raise SessionRevisionError(f"{field} contains an unknown enum value") from error


def _parse_budgets(value: object) -> SessionBudgets:
    payload = _expect_object(value, label="state.authorization.budgets")
    _expect_keys(
        payload,
        {
            "max_rounds",
            "max_tool_calls",
            "max_runtime_seconds",
            "max_sample_rows",
            "max_output_bytes",
        },
        label="state.authorization.budgets",
    )
    return SessionBudgets(
        max_rounds=_expect_int(payload["max_rounds"], field="max_rounds"),
        max_tool_calls=_expect_int(payload["max_tool_calls"], field="max_tool_calls"),
        max_runtime_seconds=_expect_int(
            payload["max_runtime_seconds"], field="max_runtime_seconds"
        ),
        max_sample_rows=_expect_int(payload["max_sample_rows"], field="max_sample_rows"),
        max_output_bytes=_expect_int(payload["max_output_bytes"], field="max_output_bytes"),
    )


def _parse_authorization(value: object) -> SessionAuthorization:
    payload = _expect_object(value, label="state.authorization")
    _expect_keys(
        payload,
        {
            "session_id",
            "question",
            "artifact_ids",
            "allowed_checks",
            "budgets",
            "required_stop_conditions",
            "allow_plots",
            "allow_followup_reports",
            "known_contract_risks",
        },
        label="state.authorization",
    )
    stop_values = _expect_str_tuple(
        payload["required_stop_conditions"], field="required_stop_conditions"
    )
    return SessionAuthorization(
        session_id=_expect_str(payload["session_id"], field="session_id"),
        question=_expect_str(payload["question"], field="question"),
        artifact_ids=_expect_str_tuple(payload["artifact_ids"], field="artifact_ids"),
        allowed_checks=_expect_str_tuple(payload["allowed_checks"], field="allowed_checks"),
        budgets=_parse_budgets(payload["budgets"]),
        required_stop_conditions=tuple(StopReason(item) for item in stop_values),
        allow_plots=_expect_bool(payload["allow_plots"], field="allow_plots"),
        allow_followup_reports=_expect_bool(
            payload["allow_followup_reports"], field="allow_followup_reports"
        ),
        known_contract_risks=_expect_str_tuple(
            payload["known_contract_risks"], field="known_contract_risks"
        ),
    )


def _parse_request(value: object) -> SessionToolRequest:
    payload = _expect_object(value, label="tool_request")
    _expect_keys(
        payload,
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
        label="tool_request",
    )
    return SessionToolRequest(
        request_id=_expect_str(payload["request_id"], field="request_id"),
        session_id=_expect_str(payload["session_id"], field="session_id"),
        check_id=_expect_str(payload["check_id"], field="check_id"),
        artifact_id=_expect_str(payload["artifact_id"], field="artifact_id"),
        parameters=_expect_json_dict(payload["parameters"], field="parameters"),
        finding_ids=_expect_str_tuple(payload["finding_ids"], field="finding_ids"),
        predicted_runtime_seconds=_expect_int(
            payload["predicted_runtime_seconds"], field="predicted_runtime_seconds"
        ),
        predicted_sample_rows=_expect_int(
            payload["predicted_sample_rows"], field="predicted_sample_rows"
        ),
        predicted_output_bytes=_expect_int(
            payload["predicted_output_bytes"], field="predicted_output_bytes"
        ),
    )


def _parse_resource_usage(value: object) -> SessionResourceUsage:
    payload = _expect_object(value, label="resource_usage")
    _expect_keys(
        payload,
        {"runtime_seconds", "sample_rows", "output_bytes"},
        label="resource_usage",
    )
    return SessionResourceUsage(
        runtime_seconds=_expect_int(payload["runtime_seconds"], field="runtime_seconds"),
        sample_rows=_expect_int(payload["sample_rows"], field="sample_rows"),
        output_bytes=_expect_int(payload["output_bytes"], field="output_bytes"),
    )


def _parse_tool_result(value: object) -> SessionToolResult:
    payload = _expect_object(value, label="tool_result")
    _expect_keys(
        payload,
        {
            "request_id",
            "session_id",
            "check_id",
            "artifact_id",
            "evidence_run_id",
            "status",
            "parameters",
            "finding_ids",
            "measured_values",
            "sampling",
            "coverage",
            "warnings",
            "unresolved_contract_notes",
            "resource_usage",
        },
        label="tool_result",
    )
    return SessionToolResult(
        request_id=_expect_str(payload["request_id"], field="request_id"),
        session_id=_expect_str(payload["session_id"], field="session_id"),
        check_id=_expect_str(payload["check_id"], field="check_id"),
        artifact_id=_expect_str(payload["artifact_id"], field="artifact_id"),
        evidence_run_id=_expect_str(payload["evidence_run_id"], field="evidence_run_id"),
        status=cast(
            SessionToolStatus,
            _enum(payload["status"], SessionToolStatus, field="status"),
        ),
        parameters=_expect_json_dict(payload["parameters"], field="parameters"),
        finding_ids=_expect_str_tuple(payload["finding_ids"], field="finding_ids"),
        measured_values=_expect_json_dict(
            payload["measured_values"], field="measured_values"
        ),
        sampling=_expect_json_dict(payload["sampling"], field="sampling"),
        coverage=_expect_json_dict(payload["coverage"], field="coverage"),
        warnings=_expect_str_tuple(payload["warnings"], field="warnings"),
        unresolved_contract_notes=_expect_str_tuple(
            payload["unresolved_contract_notes"], field="unresolved_contract_notes"
        ),
        resource_usage=_parse_resource_usage(payload["resource_usage"]),
    )


def _parse_hypothesis(value: object) -> SessionHypothesis:
    payload = _expect_object(value, label="hypothesis")
    _expect_keys(
        payload,
        {
            "hypothesis_id",
            "proposition",
            "status",
            "supporting_finding_ids",
            "contradicting_finding_ids",
        },
        label="hypothesis",
    )
    return SessionHypothesis(
        hypothesis_id=_expect_str(payload["hypothesis_id"], field="hypothesis_id"),
        proposition=_expect_str(payload["proposition"], field="proposition"),
        status=cast(
            HypothesisStatus,
            _enum(payload["status"], HypothesisStatus, field="status"),
        ),
        supporting_finding_ids=_expect_str_tuple(
            payload["supporting_finding_ids"], field="supporting_finding_ids"
        ),
        contradicting_finding_ids=_expect_str_tuple(
            payload["contradicting_finding_ids"], field="contradicting_finding_ids"
        ),
    )


def _parse_stop(value: object) -> SessionStop | None:
    if value is None:
        return None
    payload = _expect_object(value, label="state.stop")
    _expect_keys(
        payload,
        {
            "reason",
            "rationale",
            "supporting_finding_ids",
            "contradicting_finding_ids",
            "unresolved_risks",
            "suggested_human_actions",
        },
        label="state.stop",
    )
    return SessionStop(
        reason=cast(StopReason, _enum(payload["reason"], StopReason, field="reason")),
        rationale=_expect_str(payload["rationale"], field="rationale"),
        supporting_finding_ids=_expect_str_tuple(
            payload["supporting_finding_ids"], field="supporting_finding_ids"
        ),
        contradicting_finding_ids=_expect_str_tuple(
            payload["contradicting_finding_ids"], field="contradicting_finding_ids"
        ),
        unresolved_risks=_expect_str_tuple(
            payload["unresolved_risks"], field="unresolved_risks"
        ),
        suggested_human_actions=_expect_str_tuple(
            payload["suggested_human_actions"], field="suggested_human_actions"
        ),
    )


def _parse_budget_usage(value: object) -> SessionBudgetUsage:
    payload = _expect_object(value, label="state.budget_usage")
    _expect_keys(
        payload,
        {"rounds", "tool_calls", "runtime_seconds", "sample_rows", "output_bytes"},
        label="state.budget_usage",
    )
    return SessionBudgetUsage(
        rounds=_expect_int(payload["rounds"], field="rounds"),
        tool_calls=_expect_int(payload["tool_calls"], field="tool_calls"),
        runtime_seconds=_expect_int(payload["runtime_seconds"], field="runtime_seconds"),
        sample_rows=_expect_int(payload["sample_rows"], field="sample_rows"),
        output_bytes=_expect_int(payload["output_bytes"], field="output_bytes"),
    )


def _parse_review(value: object) -> SessionFinalReview | None:
    if value is None:
        return None
    payload = _expect_object(value, label="review")
    _expect_keys(
        payload,
        {
            "session_id",
            "reviewer",
            "reviewed_at_utc",
            "disposition",
            "rationale",
            "finding_ids",
        },
        label="review",
    )
    try:
        reviewed_at = datetime.fromisoformat(
            _expect_str(payload["reviewed_at_utc"], field="reviewed_at_utc")
        )
    except ValueError as error:
        raise SessionRevisionError("reviewed_at_utc is not a valid ISO timestamp") from error
    return SessionFinalReview(
        session_id=_expect_str(payload["session_id"], field="session_id"),
        reviewer=_expect_str(payload["reviewer"], field="reviewer"),
        reviewed_at_utc=reviewed_at,
        disposition=cast(
            HumanDisposition,
            _enum(payload["disposition"], HumanDisposition, field="disposition"),
        ),
        rationale=_expect_str(payload["rationale"], field="rationale"),
        finding_ids=_expect_str_tuple(payload["finding_ids"], field="finding_ids"),
    )


def parse_session_state(value: object) -> InvestigationState:
    """Strictly reconstruct one persisted Level 2 state."""
    payload = _expect_object(value, label="state")
    _expect_keys(
        payload,
        {
            "authorization",
            "phase",
            "tool_requests",
            "tool_results",
            "finding_ids",
            "hypotheses",
            "skipped_check_signatures",
            "budget_usage",
            "stop",
            "final_summary",
        },
        label="state",
    )
    requests = payload["tool_requests"]
    results = payload["tool_results"]
    hypotheses = payload["hypotheses"]
    if not isinstance(requests, list) or not isinstance(results, list):
        raise SessionRevisionError("tool_requests and tool_results must be lists")
    if not isinstance(hypotheses, list):
        raise SessionRevisionError("hypotheses must be a list")
    final_summary = payload["final_summary"]
    if final_summary is not None and not isinstance(final_summary, str):
        raise SessionRevisionError("final_summary must be a string or null")
    try:
        state = InvestigationState(
            authorization=_parse_authorization(payload["authorization"]),
            phase=cast(
                InvestigationPhase,
                _enum(payload["phase"], InvestigationPhase, field="phase"),
            ),
            tool_requests=tuple(_parse_request(item) for item in requests),
            tool_results=tuple(_parse_tool_result(item) for item in results),
            finding_ids=_expect_str_tuple(payload["finding_ids"], field="finding_ids"),
            hypotheses=tuple(_parse_hypothesis(item) for item in hypotheses),
            skipped_check_signatures=_expect_str_tuple(
                payload["skipped_check_signatures"], field="skipped_check_signatures"
            ),
            budget_usage=_parse_budget_usage(payload["budget_usage"]),
            stop=_parse_stop(payload["stop"]),
            final_summary=final_summary,
        )
    except (TypeError, ValueError) as error:
        raise SessionRevisionError(f"persisted state violates its contract: {error}") from error
    return state


def _canonical_state_bytes(state: InvestigationState) -> bytes:
    return json.dumps(
        state.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def state_digest(state: InvestigationState) -> str:
    """Return the stable digest identifying one complete session state."""
    return hashlib.sha256(_canonical_state_bytes(state)).hexdigest()


def _read_json(path: Path, *, label: str) -> dict[str, object]:
    if not path.is_file():
        raise SessionRevisionError(f"Missing {label}: {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SessionRevisionError(f"Could not read {label}: {path.name}") from error
    return _expect_object(value, label=label)


def _atomic_write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _atomic_create(path: Path, payload: object) -> None:
    if path.exists():
        existing = _read_json(path, label=path.name)
        if existing != payload:
            raise SessionConflictError(f"Audit event already exists: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        try:
            os.link(temporary_name, path)
        except FileExistsError:
            existing = _read_json(path, label=path.name)
            if existing != payload:
                raise SessionConflictError(f"Audit event already exists: {path.name}")
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _ensure_append_only(previous: InvestigationState, current: InvestigationState) -> None:
    prefix_fields = (
        ("tool_requests", previous.tool_requests, current.tool_requests),
        ("tool_results", previous.tool_results, current.tool_results),
        ("finding_ids", previous.finding_ids, current.finding_ids),
        ("hypotheses", previous.hypotheses, current.hypotheses),
        (
            "skipped_check_signatures",
            previous.skipped_check_signatures,
            current.skipped_check_signatures,
        ),
    )
    for label, old_values, new_values in prefix_fields:
        if new_values[: len(old_values)] != old_values:
            raise SessionConflictError(f"Session {label} are append-only")

    previous_usage = previous.budget_usage.to_dict()
    current_usage = current.budget_usage.to_dict()
    for field in ("rounds", "tool_calls", "runtime_seconds", "sample_rows", "output_bytes"):
        old_value = previous_usage[field]
        new_value = current_usage[field]
        if not isinstance(old_value, int) or not isinstance(new_value, int):
            raise SessionRevisionError(f"Budget field {field} must be an integer")
        if new_value < old_value:
            raise SessionConflictError(f"Session budget {field} cannot decrease")
    if previous.stop is not None and current.stop != previous.stop:
        raise SessionConflictError("Session stop decision is immutable")
    if previous.final_summary is not None and current.final_summary != previous.final_summary:
        raise SessionConflictError("Session final_summary is immutable")


class SessionService:
    """Typed persistence and execution service consumed by Marimo and agents."""

    def __init__(self, *, project_root: Path, sessions_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.sessions_root = sessions_root.resolve()
        self.sessions_root.mkdir(parents=True, exist_ok=True)

    def _validate_session_id(self, session_id: str) -> str:
        if SESSION_ID_PATTERN.fullmatch(session_id) is None:
            raise ValueError("session_id contains unsupported path characters")
        return session_id

    def _session_dir(self, session_id: str) -> Path:
        return self.sessions_root / self._validate_session_id(session_id)

    @contextmanager
    def _lock(self, session_id: str) -> Iterator[None]:
        lock_dir = self.sessions_root / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        path = lock_dir / f"{self._validate_session_id(session_id)}.lock"
        with path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _event_path(self, session_id: str, revision: int) -> Path:
        return self._session_dir(session_id) / "history" / f"{revision:08d}.json"

    def _parse_event(self, value: object) -> SessionEvent:
        payload = _expect_object(value, label="event")
        _expect_keys(
            payload,
            {
                "schema_version",
                "revision",
                "operation",
                "previous_digest",
                "state_digest",
                "state",
                "review",
            },
            label="event",
        )
        if _expect_int(payload["schema_version"], field="schema_version") != SESSION_SCHEMA_VERSION:
            raise SessionRevisionError("Unsupported session schema_version")
        previous_digest = payload["previous_digest"]
        if previous_digest is not None and not isinstance(previous_digest, str):
            raise SessionRevisionError("event.previous_digest must be a string or null")
        state = parse_session_state(payload["state"])
        digest = _expect_str(payload["state_digest"], field="state_digest")
        if state_digest(state) != digest:
            raise SessionRevisionError("event state_digest does not match state")
        return SessionEvent(
            revision=_expect_int(payload["revision"], field="revision"),
            operation=_expect_str(payload["operation"], field="operation"),
            previous_digest=previous_digest,
            state_digest=digest,
            state=state,
            review=_parse_review(payload["review"]),
        )

    def _latest_event(self, session_id: str) -> SessionEvent:
        history = self._session_dir(session_id) / "history"
        paths = sorted(history.glob("*.json")) if history.is_dir() else []
        if not paths:
            raise SessionRevisionError(f"Session has no audit history: {session_id}")
        events = [self._parse_event(_read_json(path, label="event")) for path in paths]
        events.sort(key=lambda event: event.revision)
        for expected_revision, event in enumerate(events, start=1):
            if event.revision != expected_revision:
                raise SessionRevisionError("Session audit revisions are not contiguous")
            if expected_revision == 1:
                if event.previous_digest is not None:
                    raise SessionRevisionError("Initial event must have no previous digest")
            elif event.previous_digest != events[expected_revision - 2].state_digest:
                raise SessionRevisionError("Session audit digest chain is invalid")
        return events[-1]

    def create(self, state: InvestigationState) -> SessionSnapshot:
        """Persist one new session with immutable initial authorization."""
        session_id = self._validate_session_id(state.authorization.session_id)
        with self._lock(session_id):
            session_dir = self._session_dir(session_id)
            if session_dir.exists():
                latest = self._latest_event(session_id)
                if latest.state != state:
                    raise SessionConflictError(f"Session already exists: {session_id}")
                return SessionSnapshot(
                    state=latest.state,
                    revision=latest.revision,
                    state_digest=latest.state_digest,
                    review=latest.review,
                )
            session_dir.mkdir(parents=True)
            digest = state_digest(state)
            event = SessionEvent(
                revision=1,
                operation="create",
                previous_digest=None,
                state_digest=digest,
                state=state,
            )
            _atomic_create(self._event_path(session_id, 1), event.to_dict())
            snapshot = SessionSnapshot(state=state, revision=1, state_digest=digest)
            _atomic_write(session_dir / "session.json", snapshot.to_dict())
            return snapshot

    def observe_snapshot(self, session_id: str) -> SessionSnapshot:
        """Load and validate the latest session snapshot without repairing disk state."""
        self._validate_session_id(session_id)
        event = self._latest_event(session_id)
        return SessionSnapshot(
            state=event.state,
            revision=event.revision,
            state_digest=event.state_digest,
            review=event.review,
        )

    def run_registered_readonly_check(
        self,
        request: SessionToolRequest,
        *,
        expected_revision: int,
    ) -> SessionSnapshot:
        """Execute one authorized check and append its request and result together."""
        if (
            not isinstance(expected_revision, int)
            or isinstance(expected_revision, bool)
            or expected_revision < 1
        ):
            raise ValueError("expected_revision must be a positive integer")
        snapshot = self.observe_snapshot(request.session_id)
        if expected_revision != snapshot.revision:
            raise SessionConflictError(
                f"Stale revision {expected_revision}; current revision is {snapshot.revision}"
            )
        if snapshot.review is not None:
            raise SessionConflictError("Reviewed session state is immutable")
        validate_registered_request(
            CheckRequest(
                check_id=request.check_id,
                artifact_id=request.artifact_id,
                parameters=request.parameters,
                finding_ids=request.finding_ids,
            )
        )
        selected = select_registered_check(snapshot.state, request)
        result = execute_session_check(selected, project_root=self.project_root)
        completed = record_tool_result(selected, result)
        return self.update(
            completed,
            expected_revision=expected_revision,
            operation=f"registered-check:{request.request_id}",
        )

    def observe(self, session_id: str) -> SessionSnapshot:
        """Load and validate the latest recoverable session snapshot."""
        self._validate_session_id(session_id)
        with self._lock(session_id):
            event = self._latest_event(session_id)
            snapshot = SessionSnapshot(
                state=event.state,
                revision=event.revision,
                state_digest=event.state_digest,
                review=event.review,
            )
            _atomic_write(self._session_dir(session_id) / "session.json", snapshot.to_dict())
            return snapshot

    def update(
        self,
        state: InvestigationState,
        *,
        expected_revision: int,
        operation: str,
        review: SessionFinalReview | None = None,
    ) -> SessionSnapshot:
        """Append one optimistic-revision update without overwriting conflicting work."""
        session_id = self._validate_session_id(state.authorization.session_id)
        if not operation.strip():
            raise ValueError("operation cannot be empty")
        with self._lock(session_id):
            latest = self._latest_event(session_id)
            if expected_revision != latest.revision:
                raise SessionConflictError(
                    f"Stale revision {expected_revision}; current revision is {latest.revision}"
                )
            if state.authorization.to_dict() != latest.state.authorization.to_dict():
                raise SessionConflictError("Session authorization is immutable")
            if latest.review is not None:
                if review == latest.review and state == latest.state:
                    return SessionSnapshot(
                        state=latest.state,
                        revision=latest.revision,
                        state_digest=latest.state_digest,
                        review=latest.review,
                    )
                raise SessionConflictError("Reviewed session state is immutable")
            selected_review = review
            if selected_review is not None and selected_review.session_id != session_id:
                raise SessionConflictError("Human review session_id does not match session")
            _ensure_append_only(latest.state, state)
            revision = latest.revision + 1
            digest = state_digest(state)
            event = SessionEvent(
                revision=revision,
                operation=operation,
                previous_digest=latest.state_digest,
                state_digest=digest,
                state=state,
                review=selected_review,
            )
            _atomic_create(self._event_path(session_id, revision), event.to_dict())
            snapshot = SessionSnapshot(
                state=state,
                revision=revision,
                state_digest=digest,
                review=selected_review,
            )
            _atomic_write(self._session_dir(session_id) / "session.json", snapshot.to_dict())
            return snapshot

    def start_fixture_session(self) -> SessionSnapshot:
        """Create a provider-independent fixture session for Marimo or automation."""
        return self.create(
            initialize_deterministic_fixture_investigation(project_root=self.project_root)
        )

    def run(
        self,
        session_id: str,
        *,
        adapter: SessionAdapter = SessionAdapter.LANGGRAPH,
        planner: InvestigationPlanner | None = None,
        expected_revision: int | None = None,
    ) -> SessionSnapshot:
        """Run or resume a persisted session through a bounded in-process adapter."""
        snapshot = self.observe(session_id)
        if expected_revision is not None and expected_revision != snapshot.revision:
            raise SessionConflictError(
                f"Stale revision {expected_revision}; current revision is {snapshot.revision}"
            )
        if snapshot.state.phase in (
            InvestigationPhase.STOPPED,
            InvestigationPhase.APPROVAL_REQUIRED,
        ):
            return snapshot
        if snapshot.state.phase in (
            InvestigationPhase.EVALUATE_EVIDENCE,
            InvestigationPhase.BLOCKED,
            InvestigationPhase.UNAVAILABLE,
        ):
            decision = evaluate_session_progress(snapshot.state)
            if decision.action is SessionPolicyAction.STOP:
                stopped = stop_session(
                    snapshot.state,
                    make_session_stop(decision),
                    decision.rationale,
                )
                return self.update(
                    stopped,
                    expected_revision=snapshot.revision,
                    operation=f"resume:stop:{decision.reason.value if decision.reason else 'unknown'}",
                )

        latest_snapshot = snapshot

        def checkpoint(state: InvestigationState, operation: str) -> None:
            nonlocal latest_snapshot
            latest_snapshot = self.update(
                state,
                expected_revision=latest_snapshot.revision,
                operation=f"run:{adapter.value}:{operation}",
            )

        if adapter is SessionAdapter.DETERMINISTIC:
            state = run_deterministic_investigation(
                snapshot.state,
                project_root=self.project_root,
                planner=planner,
                checkpoint=checkpoint,
            )
        else:
            run = invoke_langgraph_investigation(
                snapshot.state,
                project_root=self.project_root,
                planner=planner,
                checkpoint=checkpoint,
            )
            state = run.investigation
        if latest_snapshot.state != state:
            latest_snapshot = self.update(
                state,
                expected_revision=latest_snapshot.revision,
                operation=f"run:{adapter.value}:final",
            )
        return latest_snapshot

    def review(
        self,
        review: SessionFinalReview,
        *,
        expected_revision: int | None = None,
    ) -> SessionSnapshot:
        """Persist one immutable human disposition after investigation completion."""
        snapshot = self.observe(review.session_id)
        if expected_revision is not None and expected_revision != snapshot.revision:
            raise SessionConflictError(
                f"Stale revision {expected_revision}; current revision is {snapshot.revision}"
            )
        if snapshot.state.phase is not InvestigationPhase.STOPPED:
            raise SessionServiceError("Human review requires a stopped session")
        unknown = set(review.finding_ids) - set(snapshot.state.finding_ids)
        if unknown:
            raise SessionServiceError(
                f"Human review cites unknown finding_id: {sorted(unknown)[0]}"
            )
        return self.update(
            snapshot.state,
            expected_revision=snapshot.revision,
            operation="review",
            review=review,
        )

    def list_sessions(self) -> tuple[str, ...]:
        """List valid persisted session IDs without loading or mutating them."""
        return tuple(
            sorted(
                path.name
                for path in self.sessions_root.iterdir()
                if path.is_dir() and path.name != ".locks"
                and (path / "history").is_dir()
            )
        )
