"""MCP request construction and response compaction for Level 2 checks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import cast

from bayes_demand_fcst.eda.checks import validate_registered_request
from bayes_demand_fcst.eda.contracts import CheckRequest, JSONValue
from bayes_demand_fcst.eda.session_service import SessionSnapshot
from bayes_demand_fcst.eda.session_contracts import (
    InvestigationPhase,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
)

MAX_SESSION_CHECK_PARAMETERS_BYTES = 8_192
MAX_SESSION_CHECK_RESPONSE_BYTES = 65_536


class SessionCheckRequestError(ValueError):
    """Raised for malformed MCP Level 2 request values."""


class SessionCheckAuthorizationError(ValueError):
    """Raised when a request exceeds the persisted human authorization."""


class SessionCheckStateError(ValueError):
    """Raised when a session is not ready for a registered check."""


class SessionCheckBudgetError(ValueError):
    """Raised when no authorized budget remains for a registered check."""


@dataclass(frozen=True, slots=True)
class SessionCheckView:
    """Compact Level 2 result and safe interpretation limits."""

    value: dict[str, JSONValue]
    status: SessionToolStatus
    evidence: tuple[dict[str, JSONValue], ...]
    warnings: tuple[str, ...]
    unresolved_contract_notes: tuple[str, ...]
    approval_required: bool
    error_message: str | None = None


def build_session_check_request(
    snapshot: SessionSnapshot,
    *,
    expected_revision: int,
    check_id: str,
    artifact_id: str,
    parameters: dict[str, object],
) -> SessionToolRequest:
    """Build one immutable request from persisted authorization and remaining budget."""
    if (
        not isinstance(expected_revision, int)
        or isinstance(expected_revision, bool)
        or expected_revision < 1
    ):
        raise SessionCheckRequestError("expected_revision must be a positive integer")
    if expected_revision != snapshot.revision:
        raise SessionCheckStateError("The session revision is stale.")
    if snapshot.state.phase is not InvestigationPhase.SELECT_CHECK:
        raise SessionCheckStateError(
            "The session is not ready to select a registered check."
        )
    if snapshot.review is not None:
        raise SessionCheckAuthorizationError("The reviewed session is immutable.")
    if not isinstance(check_id, str) or not check_id:
        raise SessionCheckRequestError("check_id must be a non-empty string")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise SessionCheckRequestError("artifact_id must be a non-empty string")
    authorization = snapshot.state.authorization
    if check_id not in authorization.allowed_checks:
        raise SessionCheckAuthorizationError("The check is not authorized by the session.")
    if artifact_id not in authorization.artifact_ids:
        raise SessionCheckAuthorizationError("The artifact is not authorized by the session.")
    normalized_parameters = _normalize_parameters(parameters)
    check_request = CheckRequest(
        check_id=check_id,
        artifact_id=artifact_id,
        parameters=normalized_parameters,
        finding_ids=snapshot.state.finding_ids,
    )
    try:
        registered = validate_registered_request(check_request)
    except ValueError as error:
        raise SessionCheckRequestError("The registered check request is invalid.") from error

    budgets = authorization.budgets
    usage = snapshot.state.budget_usage
    remaining_rounds = budgets.max_rounds - usage.rounds
    remaining_tool_calls = budgets.max_tool_calls - usage.tool_calls
    remaining_runtime = budgets.max_runtime_seconds - usage.runtime_seconds
    remaining_rows = budgets.max_sample_rows - usage.sample_rows
    remaining_output = budgets.max_output_bytes - usage.output_bytes
    if remaining_rounds < 1 or remaining_tool_calls < 1:
        raise SessionCheckBudgetError("The session has no remaining check capacity.")
    predicted_rows = min(registered.max_rows, remaining_rows)
    predicted_runtime = remaining_runtime
    predicted_output = min(MAX_SESSION_CHECK_RESPONSE_BYTES, remaining_output)
    if predicted_rows < 1 or predicted_runtime < 1 or predicted_output < 1:
        raise SessionCheckBudgetError("The session has no remaining authorized resources.")

    identity: dict[str, JSONValue] = {
        "session_id": authorization.session_id,
        "expected_revision": expected_revision,
        "check_id": check_id,
        "artifact_id": artifact_id,
        "parameters": normalized_parameters,
        "finding_ids": list(snapshot.state.finding_ids),
    }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    request = SessionToolRequest(
        request_id=f"mcp_{hashlib.sha256(encoded).hexdigest()[:16]}",
        session_id=authorization.session_id,
        check_id=check_id,
        artifact_id=artifact_id,
        parameters=normalized_parameters,
        finding_ids=snapshot.state.finding_ids,
        predicted_runtime_seconds=predicted_runtime,
        predicted_sample_rows=predicted_rows,
        predicted_output_bytes=predicted_output,
    )
    try:
        authorization.authorize_tool_request(request)
    except ValueError as error:
        raise SessionCheckAuthorizationError(
            "The request exceeds the persisted session authorization."
        ) from error
    return request


def compact_session_check_view(snapshot: SessionSnapshot) -> SessionCheckView:
    """Return a bounded result without local artifact paths or sensitive errors."""
    if not snapshot.state.tool_results:
        raise SessionCheckRequestError("The session has no completed tool result.")
    result = snapshot.state.tool_results[-1]
    payload = result.to_dict()
    sampling = _object(payload.get("sampling"), field="sampling")
    compact_sampling = dict(sampling)
    selected_files = _list(
        compact_sampling.pop("selected_files", []), field="sampling.selected_files"
    )
    compact_sampling["selected_file_count"] = len(selected_files)
    payload["sampling"] = compact_sampling

    warnings = result.warnings
    unresolved = result.unresolved_contract_notes
    error_message: str | None = None
    if result.status in (SessionToolStatus.ERROR, SessionToolStatus.UNAVAILABLE):
        warnings = ()
        error_message = "The authorized check could not return deterministic evidence."
        unresolved = (error_message,)

    value: dict[str, JSONValue] = {
        "schema_version": 1,
        "resource_type": "session_check_result",
        "session_id": snapshot.state.authorization.session_id,
        "revision": snapshot.revision,
        "state_digest": snapshot.state_digest,
        "phase": snapshot.state.phase.value,
        "budget_usage": snapshot.state.budget_usage.to_dict(),
        "tool_result": payload,
    }
    encoded = _canonical_json(value)
    if len(encoded) > MAX_SESSION_CHECK_RESPONSE_BYTES:
        raise SessionCheckRequestError("The compact session check result exceeds its limit.")

    evidence = tuple(
        {
            "source": "bayes_demand_fcst.eda.session_executor.execute_session_check",
            "resource_id": result.request_id,
            "finding_id": finding_id,
        }
        for finding_id in result.finding_ids
    )
    return SessionCheckView(
        value=value,
        status=result.status,
        evidence=evidence,
        warnings=warnings,
        unresolved_contract_notes=unresolved,
        approval_required=result.status is SessionToolStatus.APPROVAL_REQUIRED,
        error_message=error_message,
    )


def _normalize_parameters(parameters: object) -> dict[str, JSONValue]:
    if not isinstance(parameters, dict) or any(not isinstance(key, str) for key in parameters):
        raise SessionCheckRequestError("parameters must be an object with string keys")
    try:
        encoded = _canonical_json(cast(dict[str, JSONValue], parameters))
    except (TypeError, ValueError) as error:
        raise SessionCheckRequestError("parameters must contain finite JSON values") from error
    if len(encoded) > MAX_SESSION_CHECK_PARAMETERS_BYTES:
        raise SessionCheckRequestError("parameters exceed the input size limit")
    return cast(dict[str, JSONValue], json.loads(encoded.decode("utf-8")))


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _object(value: object, *, field: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise SessionCheckRequestError(f"{field} must be an object")
    return cast(dict[str, JSONValue], value)


def _list(value: object, *, field: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise SessionCheckRequestError(f"{field} must be a list")
    return cast(list[JSONValue], value)
