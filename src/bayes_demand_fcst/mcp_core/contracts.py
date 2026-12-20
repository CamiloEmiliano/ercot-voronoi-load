"""Transport-independent result and error contracts for project inspection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from typing import Final

from bayes_demand_fcst.eda.contracts import JSONValue

MAX_RESOURCE_ID_LENGTH: Final = 128


class ResourceKind(StrEnum):
    """Resource categories exposed by the direct inspection service."""

    ARTIFACT = "artifact"
    CONTRACT = "contract"
    CHECK = "check"
    REPORT = "report"
    SESSION = "session"
    PIPELINE = "pipeline"
    PROJECT = "project"


class McpResultStatus(StrEnum):
    """Stable statuses shared by direct services and later MCP adapters."""

    OK = "ok"
    WARNING = "warning"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class McpErrorCode(StrEnum):
    """Stable, non-sensitive error codes for direct and protocol callers."""

    INVALID_RESOURCE_ID = "invalid_resource_id"
    UNKNOWN_RESOURCE_ID = "unknown_resource_id"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    INVALID_RESOURCE_RECORD = "invalid_resource_record"
    PATH_ESCAPE = "path_escape"
    DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
    SUBPROCESS_TIMEOUT = "subprocess_timeout"
    OUTPUT_LIMIT_EXCEEDED = "output_limit_exceeded"
    SUBPROCESS_FAILED = "subprocess_failed"
    INVALID_SESSION_CHECK_REQUEST = "invalid_session_check_request"
    SESSION_CHECK_UNAUTHORIZED = "session_check_unauthorized"
    SESSION_CHECK_BUDGET_EXCEEDED = "session_check_budget_exceeded"
    SESSION_CHECK_NOT_READY = "session_check_not_ready"
    SESSION_CONFLICT = "session_conflict"
    SESSION_CHECK_FAILED = "session_check_failed"


@dataclass(frozen=True, slots=True)
class McpError:
    """Bounded error information without local paths or tracebacks."""

    code: McpErrorCode
    message: str

    def __post_init__(self) -> None:
        if not self.message or not self.message.strip():
            raise ValueError("message cannot be empty")

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a canonical JSON-compatible error."""
        return {"code": self.code.value, "message": self.message}


@dataclass(frozen=True, slots=True)
class McpResult:
    """Canonical result envelope for one explicit resource inspection."""

    status: McpResultStatus
    result_id: str
    resource_kind: ResourceKind
    resource_id: str
    value: dict[str, JSONValue]
    evidence: tuple[dict[str, JSONValue], ...] = ()
    warnings: tuple[str, ...] = ()
    unresolved_decisions: tuple[str, ...] = ()
    approval_required: bool = False
    artifact_id: str | None = None
    error: McpError | None = None

    def __post_init__(self) -> None:
        _require_resource_id(self.resource_id, field="resource_id")
        if not self.result_id or not self.result_id.strip():
            raise ValueError("result_id cannot be empty")
        if self.artifact_id is not None:
            _require_resource_id(self.artifact_id, field="artifact_id")
        if any(not warning or not warning.strip() for warning in self.warnings):
            raise ValueError("warnings cannot contain empty values")
        if any(not decision or not decision.strip() for decision in self.unresolved_decisions):
            raise ValueError("unresolved_decisions cannot contain empty values")
        if self.status in {McpResultStatus.UNAVAILABLE, McpResultStatus.ERROR} and self.error is None:
            raise ValueError(f"{self.status.value} results require an error")
        if self.status in {McpResultStatus.OK, McpResultStatus.WARNING} and self.error is not None:
            raise ValueError(f"{self.status.value} results cannot contain an error")

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a bounded JSON-compatible result."""
        return {
            "status": self.status.value,
            "result_id": self.result_id,
            "resource_kind": self.resource_kind.value,
            "resource_id": self.resource_id,
            "artifact_id": self.artifact_id,
            "value": self.value,
            "evidence": list(self.evidence),
            "warnings": list(self.warnings),
            "unresolved_decisions": list(self.unresolved_decisions),
            "approval_required": self.approval_required,
            "error": None if self.error is None else self.error.to_dict(),
        }


def make_mcp_result(
    *,
    status: McpResultStatus,
    resource_kind: ResourceKind,
    resource_id: str,
    value: dict[str, JSONValue] | None = None,
    evidence: tuple[dict[str, JSONValue], ...] = (),
    warnings: tuple[str, ...] = (),
    unresolved_decisions: tuple[str, ...] = (),
    approval_required: bool = False,
    artifact_id: str | None = None,
    error: McpError | None = None,
) -> McpResult:
    """Build a deterministic result with an identity derived from its content."""
    result_value = {} if value is None else value
    identity: dict[str, JSONValue] = {
        "status": status.value,
        "resource_kind": resource_kind.value,
        "resource_id": resource_id,
        "artifact_id": artifact_id,
        "value": result_value,
        "evidence": list(evidence),
        "warnings": list(warnings),
        "unresolved_decisions": list(unresolved_decisions),
        "approval_required": approval_required,
        "error": None if error is None else error.to_dict(),
    }
    canonical = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    result_id = f"mcp_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"
    return McpResult(
        status=status,
        result_id=result_id,
        resource_kind=resource_kind,
        resource_id=resource_id,
        value=result_value,
        evidence=evidence,
        warnings=warnings,
        unresolved_decisions=unresolved_decisions,
        approval_required=approval_required,
        artifact_id=artifact_id,
        error=error,
    )


def _require_resource_id(value: str, *, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value or not value.strip():
        raise ValueError(f"{field} cannot be empty")
    if value != value.strip():
        raise ValueError(f"{field} cannot contain surrounding whitespace")
    if len(value) > MAX_RESOURCE_ID_LENGTH:
        raise ValueError(f"{field} cannot exceed {MAX_RESOURCE_ID_LENGTH} characters")
