"""Bounded, sanitized MCP invocation auditing for the local stdio server."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
from threading import Lock
from time import monotonic_ns
from typing import Any, cast

from mcp.server.context import CallNext, HandlerResult, ServerMiddleware, ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS
from pydantic import BaseModel, ValidationError

from bayes_demand_fcst.mcp_core.paths import PathBoundaryError, ProjectBoundary
from bayes_demand_fcst.mcp_core.registry import ResourceRegistry
from bayes_demand_fcst.mcp_core.contracts import ResourceKind
from bayes_demand_fcst.eda.checks import ALLOWED_ARTIFACT_PATHS, list_registered_checks
from bayes_demand_fcst.eda.records import RUN_ID_PATTERN

DEFAULT_MAX_AUDIT_FILE_BYTES = 262_144
DEFAULT_MAX_AUDIT_RECORD_BYTES = 8_192
_AUDITED_METHODS = frozenset(("tools/call", "resources/read"))
_ALLOWED_TOOL_NAMES = frozenset(
    (
        "get_project_overview",
        "get_pipeline_status",
        "get_data_contract",
        "inspect_artifact",
        "plan_affected_stages",
        "get_eda_evidence",
        "get_eda_review",
        "run_registered_readonly_check",
    )
)
_SAFE_REFERENCE_FIELDS = frozenset(
    (
        "artifact_id",
        "contract_id",
        "run_id",
        "session_id",
        "check_id",
        "stage_or_artifact_id",
    )
)
_TOOL_ARGUMENT_FIELDS = {
    "get_project_overview": frozenset(),
    "get_pipeline_status": frozenset(),
    "get_data_contract": frozenset(("contract_id",)),
    "inspect_artifact": frozenset(("artifact_id",)),
    "plan_affected_stages": frozenset(("stage_or_artifact_id",)),
    "get_eda_evidence": frozenset(("run_id",)),
    "get_eda_review": frozenset(("run_id",)),
    "run_registered_readonly_check": frozenset(
        ("session_id", "expected_revision", "check_id", "artifact_id", "parameters")
    ),
}
_SAFE_PARAMETER_FIELDS = frozenset(
    (
        "max_gap_hours",
        "value_column",
        "band_width_f",
    )
)
_REFERENCE_REGISTRY = ResourceRegistry()
_ALLOWED_ARTIFACT_IDS = frozenset(ALLOWED_ARTIFACT_PATHS)
_ALLOWED_CHECK_IDS = frozenset(check.check_id for check in list_registered_checks())
_ALLOWED_CONTRACT_IDS = frozenset(
    _REFERENCE_REGISTRY.list_ids(ResourceKind.CONTRACT)
)


class InvocationAuditError(RuntimeError):
    """Raised when a required invocation audit record cannot be persisted."""


@dataclass(frozen=True, slots=True)
class InvocationAuditRecord:
    """One sanitized, bounded MCP invocation audit event."""

    schema_version: int
    invocation_id: str
    phase: str
    timestamp_utc: str
    method: str
    target: str
    argument_fields: tuple[str, ...]
    parameter_fields: tuple[str, ...]
    reference_ids: tuple[tuple[str, str], ...]
    result_status: str | None
    error_code: str | None
    duration_ms: int
    response_bytes: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe audit record."""
        return {
            "schema_version": self.schema_version,
            "invocation_id": self.invocation_id,
            "phase": self.phase,
            "timestamp_utc": self.timestamp_utc,
            "method": self.method,
            "target": self.target,
            "argument_fields": list(self.argument_fields),
            "parameter_fields": list(self.parameter_fields),
            "reference_ids": dict(self.reference_ids),
            "result_status": self.result_status,
            "error_code": self.error_code,
            "duration_ms": self.duration_ms,
            "response_bytes": self.response_bytes,
        }


class InvocationAuditRecorder:
    """Append bounded, rotated JSONL audit records beneath the fixed project root."""

    def __init__(
        self,
        *,
        boundary: ProjectBoundary,
        audit_root: Path | None = None,
        max_file_bytes: int = DEFAULT_MAX_AUDIT_FILE_BYTES,
        max_record_bytes: int = DEFAULT_MAX_AUDIT_RECORD_BYTES,
    ) -> None:
        if max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive")
        if max_record_bytes < 1 or max_record_bytes > max_file_bytes:
            raise ValueError("max_record_bytes must be positive and bounded by file size")
        self._boundary = boundary
        self._audit_root = (
            boundary.project_root / "reports" / "mcp_audit"
            if audit_root is None
            else audit_root
        )
        self._max_file_bytes = max_file_bytes
        self._max_record_bytes = max_record_bytes
        self._lock = Lock()

    @property
    def audit_root(self) -> Path:
        """Return the configured audit root without creating it."""
        return self._audit_root

    def append(self, record: InvocationAuditRecord) -> None:
        """Persist one bounded audit line, rotating the prior segment if needed."""
        try:
            encoded = (
                json.dumps(
                    record.to_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
        except (TypeError, ValueError) as error:
            raise InvocationAuditError("The invocation audit record is not serializable.") from error
        if len(encoded) > self._max_record_bytes:
            raise InvocationAuditError("The invocation audit record exceeds its limit.")

        with self._lock:
            try:
                if self._audit_root.is_symlink():
                    raise InvocationAuditError("The invocation audit root cannot be a symlink.")
                root = self._boundary.resolve_existing_path(self._audit_root)
                root.mkdir(parents=True, exist_ok=True)
                root = self._boundary.resolve_existing_path(root)
                current_candidate = root / "invocations.jsonl"
                previous_candidate = root / "invocations.1.jsonl"
                if current_candidate.is_symlink() or previous_candidate.is_symlink():
                    raise InvocationAuditError("The invocation audit file cannot be a symlink.")
                current = self._boundary.resolve_existing_path(current_candidate)
                previous = self._boundary.resolve_existing_path(previous_candidate)
                current_size = current.stat().st_size if current.exists() else 0
                if current_size > 0 and current_size + len(encoded) > self._max_file_bytes:
                    previous.unlink(missing_ok=True)
                    current.replace(previous)
                with current.open("a", encoding="utf-8") as stream:
                    stream.write(encoded.decode("utf-8"))
                    stream.flush()
                    os.fsync(stream.fileno())
            except PathBoundaryError as error:
                raise InvocationAuditError("The invocation audit path is outside the project root.") from error
            except (OSError, ValueError) as error:
                raise InvocationAuditError("The invocation audit record could not be persisted.") from error

    def read_records(self) -> tuple[dict[str, object], ...]:
        """Read bounded audit segments for tests and local diagnostics."""
        records: list[dict[str, object]] = []
        root = self._boundary.resolve_existing_path(self._audit_root)
        for path in (root / "invocations.1.jsonl", root / "invocations.jsonl"):
            safe_path = self._boundary.resolve_existing_path(path)
            if not safe_path.exists():
                continue
            if not safe_path.is_file() or safe_path.is_symlink():
                raise InvocationAuditError("The invocation audit file is invalid.")
            for line in safe_path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise InvocationAuditError("The invocation audit record is invalid.")
                records.append(cast(dict[str, object], payload))
        return tuple(records)


class InvocationAuditMiddleware(ServerMiddleware[Any]):
    """Audit MCP tool/resource requests without recording raw input or output values."""

    def __init__(self, recorder: InvocationAuditRecorder) -> None:
        self._recorder = recorder

    async def __call__(
        self,
        ctx: ServerRequestContext[Any, Any],
        call_next: CallNext,
    ) -> HandlerResult:
        if ctx.method not in _AUDITED_METHODS:
            return await call_next(ctx)

        invocation_id = _invocation_id(ctx)
        started_at = monotonic_ns()
        safe_context = _safe_context(ctx.method, ctx.params)
        try:
            self._append(
                invocation_id,
                phase="started",
                method=ctx.method,
                safe_context=safe_context,
                result_status=None,
                error_code=None,
                duration_ms=0,
                response_bytes=0,
            )
        except InvocationAuditError as error:
            raise MCPError(
                INTERNAL_ERROR,
                "Invocation audit is unavailable; the request was not executed.",
            ) from error

        try:
            _validate_audited_request(ctx.method, ctx.params)
            result = await call_next(ctx)
        except asyncio.CancelledError:
            self._append_best_effort(
                invocation_id,
                phase="cancelled",
                method=ctx.method,
                safe_context=safe_context,
                result_status="cancelled",
                error_code="cancelled",
                started_at=started_at,
                response_bytes=0,
            )
            raise
        except MCPError as error:
            self._append_best_effort(
                invocation_id,
                phase="failed",
                method=ctx.method,
                safe_context=safe_context,
                result_status="error",
                error_code=str(error.code),
                started_at=started_at,
                response_bytes=0,
            )
            raise
        except ValidationError:
            self._append_best_effort(
                invocation_id,
                phase="failed",
                method=ctx.method,
                safe_context=safe_context,
                result_status="error",
                error_code=str(INVALID_PARAMS),
                started_at=started_at,
                response_bytes=0,
            )
            raise
        except Exception as error:
            self._append_best_effort(
                invocation_id,
                phase="failed",
                method=ctx.method,
                safe_context=safe_context,
                result_status="error",
                error_code=type(error).__name__,
                started_at=started_at,
                response_bytes=0,
            )
            raise

        response_bytes, result_status, error_code = _response_metadata(result)
        self._append_best_effort(
            invocation_id,
            phase="completed",
            method=ctx.method,
            safe_context=safe_context,
            result_status=result_status,
            error_code=error_code,
            started_at=started_at,
            response_bytes=response_bytes,
        )
        return result

    def _append(
        self,
        invocation_id: str,
        *,
        phase: str,
        method: str,
        safe_context: dict[str, object],
        result_status: str | None,
        error_code: str | None,
        duration_ms: int,
        response_bytes: int,
    ) -> None:
        self._recorder.append(
            InvocationAuditRecord(
                schema_version=1,
                invocation_id=invocation_id,
                phase=phase,
                timestamp_utc=datetime.now(UTC).isoformat(),
                method=method,
                target=cast(str, safe_context["target"]),
                argument_fields=cast(tuple[str, ...], safe_context["argument_fields"]),
                parameter_fields=cast(tuple[str, ...], safe_context["parameter_fields"]),
                reference_ids=cast(tuple[tuple[str, str], ...], safe_context["reference_ids"]),
                result_status=result_status,
                error_code=error_code,
                duration_ms=duration_ms,
                response_bytes=response_bytes,
            )
        )

    def _append_best_effort(self, invocation_id: str, *, started_at: int, **kwargs: Any) -> None:
        try:
            self._append(
                invocation_id,
                duration_ms=max(0, (monotonic_ns() - started_at) // 1_000_000),
                **kwargs,
            )
        except InvocationAuditError:
            return


def _invocation_id(ctx: ServerRequestContext[Any, Any]) -> str:
    identity = {
        "method": ctx.method,
        "request_id": None if ctx.request_id is None else str(ctx.request_id),
        "started_ns": monotonic_ns(),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"mcp_audit_{hashlib.sha256(encoded).hexdigest()[:16]}"


def _safe_context(method: str, params: object) -> dict[str, object]:
    mapping = params if isinstance(params, dict) else {}
    if method == "tools/call":
        name = mapping.get("name")
        target = name if isinstance(name, str) and name in _ALLOWED_TOOL_NAMES else "unknown_tool"
        raw_arguments = mapping.get("arguments")
        arguments = raw_arguments if isinstance(raw_arguments, dict) else {}
        fields = tuple(sorted(key for key in arguments if key in _SAFE_REFERENCE_FIELDS or key in {"parameters", "expected_revision"}))
        raw_parameters = arguments.get("parameters")
        parameters = raw_parameters if isinstance(raw_parameters, dict) else {}
        parameter_fields = tuple(sorted(key for key in parameters if key in _SAFE_PARAMETER_FIELDS))
        references = tuple(
            reference
            for reference in (
                _safe_reference("artifact_id", arguments.get("artifact_id")),
                _safe_reference("contract_id", arguments.get("contract_id")),
                _safe_reference("check_id", arguments.get("check_id")),
                _safe_reference("run_id", arguments.get("run_id")),
            )
            if reference is not None
        )
        return {
            "target": target,
            "argument_fields": fields,
            "parameter_fields": parameter_fields,
            "reference_ids": references,
        }

    raw_uri = mapping.get("uri")
    uri = raw_uri if isinstance(raw_uri, str) else ""
    target, references = _classify_resource_uri(uri)
    return {
        "target": target,
        "argument_fields": ("uri",) if uri else (),
        "parameter_fields": (),
        "reference_ids": references,
    }


def _classify_resource_uri(uri: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    if uri == "project://overview":
        return "project_overview", ()
    match = re.fullmatch(r"project://eda/runs/(eda_[0-9a-f]{16})/(evidence|review)", uri)
    if match is not None:
        return f"eda_{match.group(2)}", (("run_id", match.group(1)),)
    match = re.fullmatch(r"project://eda/checks/([A-Za-z0-9][A-Za-z0-9_-]{0,127})", uri)
    if match is not None:
        return "eda_check", (("check_id", match.group(1)),)
    return "unknown_resource", ()


def _response_metadata(result: HandlerResult) -> tuple[int, str, str | None]:
    if isinstance(result, BaseModel):
        payload: object = result.model_dump(mode="json", by_alias=True, exclude_none=True)
    else:
        payload = result
    try:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return 0, "ok", None
    status = "ok"
    error_code: str | None = None
    if isinstance(payload, dict):
        if payload.get("isError") is True or payload.get("is_error") is True:
            status = "error"
            error_code = "tool_error"
        structured = payload.get("structuredContent")
        if isinstance(structured, dict):
            candidate_status = structured.get("status")
            if isinstance(candidate_status, str):
                status = candidate_status
            candidate_error = structured.get("error")
            if isinstance(candidate_error, dict):
                code = candidate_error.get("code")
                if isinstance(code, str):
                    error_code = code
        contents = payload.get("contents")
        if isinstance(contents, list) and contents:
            first = contents[0]
            if isinstance(first, dict):
                text = first.get("text")
                if isinstance(text, str) and len(text.encode("utf-8")) <= DEFAULT_MAX_AUDIT_RECORD_BYTES:
                    try:
                        resource = json.loads(text)
                    except json.JSONDecodeError:
                        resource = None
                    if isinstance(resource, dict):
                        candidate_status = resource.get("status")
                        if isinstance(candidate_status, str):
                            status = candidate_status
                        candidate_error = resource.get("error")
                        if isinstance(candidate_error, dict):
                            code = candidate_error.get("code")
                            if isinstance(code, str):
                                error_code = code
    return len(encoded), status, error_code


def _safe_reference(field: str, value: object) -> tuple[str, str] | None:
    if not isinstance(value, str):
        return None
    if field == "artifact_id" and value in _ALLOWED_ARTIFACT_IDS:
        return field, value
    if field == "contract_id" and value in _ALLOWED_CONTRACT_IDS:
        return field, value
    if field == "check_id" and value in _ALLOWED_CHECK_IDS:
        return field, value
    if field == "run_id" and RUN_ID_PATTERN.fullmatch(value) is not None:
        return field, value
    return None


def _validate_audited_request(method: str, params: object) -> None:
    if method != "tools/call":
        return
    if not isinstance(params, dict):
        raise MCPError(INVALID_PARAMS, "Invalid request parameters")
    name = params.get("name")
    if not isinstance(name, str) or name not in _ALLOWED_TOOL_NAMES:
        return
    raw_arguments = params.get("arguments", {})
    if not isinstance(raw_arguments, dict) or any(
        not isinstance(key, str) for key in raw_arguments
    ):
        raise MCPError(INVALID_PARAMS, "Invalid request parameters")
    expected = _TOOL_ARGUMENT_FIELDS[name]
    actual = set(raw_arguments)
    if actual != expected:
        raise MCPError(INVALID_PARAMS, "Invalid request parameters")
