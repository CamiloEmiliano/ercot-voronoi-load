"""Session-scoped execution of the registered read-only Level 1 checks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from .checks import execute_registered_check, validate_registered_request
from .contracts import CheckRequest, CheckResult, JSONValue
from .session_contracts import (
    InvestigationPhase,
    InvestigationState,
    SessionResourceUsage,
    SessionToolRequest,
    SessionToolResult,
    SessionToolStatus,
)


class SessionExecutionError(RuntimeError):
    """Raised when a selected request cannot be executed safely."""


def _canonical_bytes(payload: object) -> int:
    return len(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
    )


def _evidence_run_id(
    request: SessionToolRequest,
    result: CheckResult | None,
) -> str:
    payload = {
        "session_id": request.session_id,
        "request_id": request.request_id,
        "check_id": request.check_id,
        "artifact_id": request.artifact_id,
        "parameters": request.parameters,
        "result": None if result is None else result.to_dict(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()[:16]
    return f"eda_{digest}"


def _active_request(state: InvestigationState) -> SessionToolRequest:
    if state.phase is not InvestigationPhase.EXECUTE_CHECK:
        raise SessionExecutionError(
            f"session check execution requires execute_check, got {state.phase.value}"
        )
    if not state.tool_requests:
        raise SessionExecutionError("execute_check state has no active request")
    return state.tool_requests[-1]


def _remaining(
    state: InvestigationState,
) -> tuple[int, int, int]:
    budgets = state.authorization.budgets
    usage = state.budget_usage
    return (
        budgets.max_runtime_seconds - usage.runtime_seconds,
        budgets.max_sample_rows - usage.sample_rows,
        budgets.max_output_bytes - usage.output_bytes,
    )


def _check_request(request: SessionToolRequest) -> CheckRequest:
    return CheckRequest(
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        parameters=request.parameters,
        finding_ids=request.finding_ids,
    )


def _result_with_size(
    *,
    request: SessionToolRequest,
    evidence_run_id: str,
    status: SessionToolStatus,
    finding_ids: tuple[str, ...],
    measured_values: dict[str, JSONValue],
    sampling: dict[str, JSONValue],
    coverage: dict[str, JSONValue],
    warnings: tuple[str, ...],
    unresolved_contract_notes: tuple[str, ...],
    runtime_seconds: int,
    sample_rows: int,
) -> SessionToolResult:
    output_bytes = 0
    while True:
        session_result = SessionToolResult(
            request_id=request.request_id,
            session_id=request.session_id,
            check_id=request.check_id,
            artifact_id=request.artifact_id,
            evidence_run_id=evidence_run_id,
            status=status,
            parameters=request.parameters,
            finding_ids=finding_ids,
            measured_values=measured_values,
            sampling=sampling,
            coverage=coverage,
            warnings=warnings,
            unresolved_contract_notes=unresolved_contract_notes,
            resource_usage=SessionResourceUsage(
                runtime_seconds=runtime_seconds,
                sample_rows=sample_rows,
                output_bytes=output_bytes,
            ),
        )
        measured_size = _canonical_bytes(session_result.to_dict())
        if measured_size == output_bytes:
            return session_result
        output_bytes = measured_size


def _failure_result(
    request: SessionToolRequest,
    *,
    status: SessionToolStatus,
    message: str,
    observed_runtime_seconds: int,
    accounted_runtime_seconds: int,
    sampling: dict[str, JSONValue] | None = None,
    coverage: dict[str, JSONValue] | None = None,
    sample_rows: int = 0,
) -> SessionToolResult:
    observed_coverage: dict[str, JSONValue] = {} if coverage is None else dict(coverage)
    observed_coverage["observed_runtime_seconds"] = observed_runtime_seconds
    return SessionToolResult(
        request_id=request.request_id,
        session_id=request.session_id,
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        evidence_run_id=_evidence_run_id(request, None),
        status=status,
        parameters=request.parameters,
        finding_ids=(),
        measured_values={},
        sampling={} if sampling is None else sampling,
        coverage=observed_coverage,
        warnings=(),
        unresolved_contract_notes=(message,),
        resource_usage=SessionResourceUsage(
            runtime_seconds=accounted_runtime_seconds,
            sample_rows=sample_rows,
            output_bytes=0,
        ),
    )


def _blocked_result(
    request: SessionToolRequest,
    *,
    evidence_run_id: str,
    status: SessionToolStatus,
    limit_messages: tuple[str, ...],
    sampling: dict[str, JSONValue],
    coverage: dict[str, JSONValue],
    observed_runtime_seconds: int,
    observed_sample_rows: int,
    observed_output_bytes: int,
    accounted_runtime_seconds: int,
    accounted_sample_rows: int,
) -> SessionToolResult:
    observed_coverage = dict(coverage)
    observed_coverage.update(
        {
            "observed_runtime_seconds": observed_runtime_seconds,
            "observed_sample_rows": observed_sample_rows,
            "observed_output_bytes": observed_output_bytes,
            "accounted_runtime_seconds": accounted_runtime_seconds,
            "accounted_sample_rows": accounted_sample_rows,
            "accounted_output_bytes": 0,
        }
    )
    return SessionToolResult(
        request_id=request.request_id,
        session_id=request.session_id,
        check_id=request.check_id,
        artifact_id=request.artifact_id,
        evidence_run_id=evidence_run_id,
        status=status,
        parameters=request.parameters,
        finding_ids=(),
        measured_values={},
        sampling=sampling,
        coverage=observed_coverage,
        warnings=limit_messages,
        unresolved_contract_notes=(
            "The deterministic result was withheld because its resource use exceeded an "
            "authorized prediction or remaining budget.",
        ),
        resource_usage=SessionResourceUsage(
            runtime_seconds=accounted_runtime_seconds,
            sample_rows=accounted_sample_rows,
            output_bytes=0,
        ),
    )


def execute_session_check(
    state: InvestigationState,
    *,
    project_root: Path,
) -> SessionToolResult:
    """Execute the active registered request without mutating session state."""
    request = _active_request(state)
    state.authorization.authorize_tool_request(request)
    if not set(request.finding_ids).issubset(state.finding_ids):
        raise SessionExecutionError("active request cites evidence not present in session state")
    if request.predicted_sample_rows < 1:
        raise SessionExecutionError("active request must predict at least one sampled row")

    remaining_runtime, remaining_rows, remaining_output = _remaining(state)
    check_request = _check_request(request)
    registered = validate_registered_request(check_request)
    max_rows = min(
        registered.max_rows,
        request.predicted_sample_rows,
        remaining_rows,
    )
    if max_rows < 1:
        raise SessionExecutionError("session has no remaining sample-row capacity")
    if request.predicted_runtime_seconds > remaining_runtime:
        raise SessionExecutionError("active request exceeds remaining runtime budget")
    if request.predicted_output_bytes > remaining_output:
        raise SessionExecutionError("active request exceeds remaining output-size budget")

    started_at = perf_counter()
    try:
        check_result = execute_registered_check(
            check_request,
            project_root=project_root,
            max_rows=max_rows,
        )
    except FileNotFoundError as error:
        observed_runtime = max(0, math.ceil(perf_counter() - started_at))
        return _failure_result(
            request,
            status=SessionToolStatus.UNAVAILABLE,
            message=str(error),
            observed_runtime_seconds=observed_runtime,
            accounted_runtime_seconds=min(observed_runtime, remaining_runtime),
        )
    except (OSError, ValueError) as error:
        observed_runtime = max(0, math.ceil(perf_counter() - started_at))
        return _failure_result(
            request,
            status=SessionToolStatus.ERROR,
            message=str(error),
            observed_runtime_seconds=observed_runtime,
            accounted_runtime_seconds=min(observed_runtime, remaining_runtime),
        )

    runtime_seconds = max(0, math.ceil(perf_counter() - started_at))
    sampling = check_result.sampling.to_dict()
    coverage = {
        "available_rows": check_result.sampling.available_rows,
        "selected_rows": check_result.sampling.selected_rows,
        "coverage_fraction": (
            check_result.sampling.selected_rows / check_result.sampling.available_rows
            if check_result.sampling.available_rows
            else 0.0
        ),
        "selected_file_count": len(check_result.sampling.selected_files),
        "available_file_count": check_result.artifact.file_count,
    }
    session_result = _result_with_size(
        request=request,
        evidence_run_id=_evidence_run_id(request, check_result),
        status=SessionToolStatus.OK,
        finding_ids=(check_result.finding.finding_id,),
        measured_values=check_result.finding.value,
        sampling=sampling,
        coverage=coverage,
        warnings=(),
        unresolved_contract_notes=(),
        runtime_seconds=runtime_seconds,
        sample_rows=check_result.sampling.selected_rows,
    )

    limit_messages: list[str] = []
    if runtime_seconds > request.predicted_runtime_seconds:
        limit_messages.append("actual runtime exceeded the request prediction")
    if check_result.sampling.selected_rows > request.predicted_sample_rows:
        limit_messages.append("actual sample rows exceeded the request prediction")
    if session_result.resource_usage.output_bytes > request.predicted_output_bytes:
        limit_messages.append("actual output size exceeded the request prediction")
    if session_result.resource_usage.runtime_seconds > remaining_runtime:
        limit_messages.append("actual runtime exceeded remaining session budget")
    if session_result.resource_usage.sample_rows > remaining_rows:
        limit_messages.append("actual sample rows exceeded remaining session budget")
    if session_result.resource_usage.output_bytes > remaining_output:
        limit_messages.append("actual output size exceeded remaining session budget")
    if not limit_messages:
        return session_result
    return _blocked_result(
        request=request,
        evidence_run_id=session_result.evidence_run_id,
        status=SessionToolStatus.BLOCKED,
        limit_messages=tuple(limit_messages),
        sampling=sampling,
        coverage=coverage,
        observed_runtime_seconds=runtime_seconds,
        observed_sample_rows=check_result.sampling.selected_rows,
        observed_output_bytes=session_result.resource_usage.output_bytes,
        accounted_runtime_seconds=min(runtime_seconds, remaining_runtime),
        accounted_sample_rows=min(check_result.sampling.selected_rows, remaining_rows),
    )
