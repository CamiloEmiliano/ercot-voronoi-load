"""Read-only Python inspection services for the future local MCP adapter."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from bayes_demand_fcst.eda.contracts import JSONValue
from bayes_demand_fcst.eda.records import load_run_record
from bayes_demand_fcst.eda.session_service import SessionService, SessionServiceError

from .contracts import (
    McpError,
    McpErrorCode,
    McpResult,
    McpResultStatus,
    ResourceKind,
    make_mcp_result,
)
from .registry import ResourceRegistry, is_well_formed_resource_id

MAX_SUMMARY_IDS = 100
_INVALID_INPUT_ID = "invalid_input"


class DirectInspectionService:
    """Expose registered project metadata without MCP transport or execution."""

    def __init__(
        self,
        *,
        project_root: Path,
        reports_root: Path | None = None,
        sessions_root: Path | None = None,
        registry: ResourceRegistry | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.reports_root = (
            reports_root if reports_root is not None else self.project_root / "reports" / "eda"
        ).resolve()
        self.sessions_root = (
            sessions_root if sessions_root is not None else self.project_root / "reports" / "eda_sessions"
        ).resolve()
        self.registry = ResourceRegistry() if registry is None else registry

    def inspect_artifact(self, artifact_id: str) -> McpResult:
        """Return registered artifact metadata without reading artifact contents."""
        return self._inspect_static(ResourceKind.ARTIFACT, artifact_id)

    def get_data_contract(self, contract_id: str) -> McpResult:
        """Return one explicitly registered, versioned data contract."""
        return self._inspect_static(ResourceKind.CONTRACT, contract_id)

    def inspect_check(self, check_id: str) -> McpResult:
        """Return registered check metadata without executing the check."""
        return self._inspect_static(ResourceKind.CHECK, check_id)

    def inspect_report(self, report_id: str) -> McpResult:
        """Return a compact Level 1 report summary by validated run ID."""
        invalid = self._invalid_result(ResourceKind.REPORT, report_id)
        if invalid is not None:
            return invalid
        if not self.registry.accepts(ResourceKind.REPORT, report_id):
            return self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=_INVALID_INPUT_ID,
                code=McpErrorCode.INVALID_RESOURCE_ID,
                message="The requested resource ID is malformed.",
            )

        run_dir = self.reports_root / report_id
        try:
            record = load_run_record(run_dir)
            summary, artifact_id, evidence, warnings = _summarize_report(record)
        except (FileNotFoundError, NotADirectoryError):
            return self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.RESOURCE_UNAVAILABLE,
                message="The requested resource is unavailable.",
            )
        except (ValueError, TypeError):
            return self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered resource record is invalid.",
            )

        return make_mcp_result(
            status=McpResultStatus.WARNING if warnings else McpResultStatus.OK,
            resource_kind=ResourceKind.REPORT,
            resource_id=report_id,
            artifact_id=artifact_id,
            value=summary,
            evidence=evidence,
            warnings=warnings,
        )

    def inspect_session(self, session_id: str) -> McpResult:
        """Return a compact Level 2 session snapshot without mutating it."""
        invalid = self._invalid_result(ResourceKind.SESSION, session_id)
        if invalid is not None:
            return invalid
        if not self.registry.accepts(ResourceKind.SESSION, session_id):
            return self._id_error_result(
                resource_kind=ResourceKind.SESSION,
                resource_id=_INVALID_INPUT_ID,
                code=McpErrorCode.INVALID_RESOURCE_ID,
                message="The requested resource ID is malformed.",
            )
        if not self.sessions_root.is_dir():
            return self._id_error_result(
                resource_kind=ResourceKind.SESSION,
                resource_id=session_id,
                code=McpErrorCode.RESOURCE_UNAVAILABLE,
                message="The requested resource is unavailable.",
            )

        try:
            snapshot = SessionService(
                project_root=self.project_root,
                sessions_root=self.sessions_root,
            ).observe_snapshot(session_id)
            summary, artifact_id, warnings = _summarize_session(snapshot.to_dict())
        except (FileNotFoundError, NotADirectoryError):
            return self._id_error_result(
                resource_kind=ResourceKind.SESSION,
                resource_id=session_id,
                code=McpErrorCode.RESOURCE_UNAVAILABLE,
                message="The requested resource is unavailable.",
            )
        except (SessionServiceError, ValueError, TypeError):
            return self._id_error_result(
                resource_kind=ResourceKind.SESSION,
                resource_id=session_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered resource record is invalid.",
            )

        return make_mcp_result(
            status=McpResultStatus.WARNING if warnings else McpResultStatus.OK,
            resource_kind=ResourceKind.SESSION,
            resource_id=session_id,
            artifact_id=artifact_id,
            value=summary,
            evidence=(
                {
                    "source": "bayes_demand_fcst.eda.session_service.SessionService.observe_snapshot",
                    "resource_id": session_id,
                    "state_digest": snapshot.state_digest,
                },
            ),
            warnings=warnings,
        )

    def list_session_ids(self) -> tuple[str, ...]:
        """List persisted session IDs when the configured session root exists."""
        if not self.sessions_root.is_dir():
            return ()
        return SessionService(
            project_root=self.project_root,
            sessions_root=self.sessions_root,
        ).list_sessions()

    def _inspect_static(self, resource_kind: ResourceKind, resource_id: str) -> McpResult:
        invalid = self._invalid_result(resource_kind, resource_id)
        if invalid is not None:
            return invalid
        resource = self.registry.get(resource_kind, resource_id)
        if resource is None:
            return self._id_error_result(
                resource_kind=resource_kind,
                resource_id=resource_id,
                code=McpErrorCode.UNKNOWN_RESOURCE_ID,
                message="The resource ID is not registered.",
            )
        return make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=resource_kind,
            resource_id=resource_id,
            artifact_id=resource_id if resource_kind is ResourceKind.ARTIFACT else None,
            value=resource.value,
            evidence=(
                {
                    "source": resource.authority,
                    "resource_id": resource_id,
                },
            ),
        )

    @staticmethod
    def _invalid_result(resource_kind: ResourceKind, resource_id: object) -> McpResult | None:
        if is_well_formed_resource_id(resource_id):
            return None
        return DirectInspectionService._id_error_result(
            resource_kind=resource_kind,
            resource_id=_INVALID_INPUT_ID,
            code=McpErrorCode.INVALID_RESOURCE_ID,
            message="The requested resource ID is malformed.",
        )

    @staticmethod
    def _id_error_result(
        *,
        resource_kind: ResourceKind,
        resource_id: str,
        code: McpErrorCode,
        message: str,
    ) -> McpResult:
        status = (
            McpResultStatus.ERROR
            if code in {McpErrorCode.INVALID_RESOURCE_ID, McpErrorCode.INVALID_RESOURCE_RECORD}
            else McpResultStatus.UNAVAILABLE
        )
        return make_mcp_result(
            status=status,
            resource_kind=resource_kind,
            resource_id=resource_id,
            error=McpError(code=code, message=message),
        )


def _summarize_report(
    record: dict[str, object],
) -> tuple[dict[str, JSONValue], str, tuple[dict[str, JSONValue], ...], tuple[str, ...]]:
    evidence = _json_object(record.get("evidence"), field="evidence")
    run_id = _text(evidence.get("run_id"), field="evidence.run_id")
    code_revision = _text(evidence.get("code_revision"), field="evidence.code_revision")
    artifact = _json_object(evidence.get("artifact"), field="evidence.artifact")
    artifact_id = _text(artifact.get("artifact_id"), field="evidence.artifact.artifact_id")
    sampling = _json_object(evidence.get("sampling"), field="evidence.sampling")
    findings = _json_list(evidence.get("findings"), field="evidence.findings")
    finding_ids = tuple(
        _text(_json_object(finding, field="evidence.finding").get("finding_id"), field="finding_id")
        for finding in findings
    )
    executed_checks = _json_list(
        evidence.get("executed_checks", []), field="evidence.executed_checks"
    )
    figures = _json_list(evidence.get("figures", []), field="evidence.figures")
    bounded_ids, warnings = _bound_ids(finding_ids, label="report findings")
    summary: dict[str, JSONValue] = {
        "run_id": run_id,
        "artifact_id": artifact_id,
        "code_revision": code_revision,
        "finding_count": len(finding_ids),
        "finding_ids": list(bounded_ids),
        "sampling": sampling,
        "executed_check_count": len(executed_checks),
        "figure_count": len(figures),
        "has_agent_response": record.get("agent_response") is not None,
        "has_human_review": record.get("human_review") is not None,
    }
    references = tuple(
        {
            "source": "bayes_demand_fcst.eda.records.load_run_record",
            "resource_id": run_id,
            "finding_id": finding_id,
        }
        for finding_id in bounded_ids
    )
    return summary, artifact_id, references, warnings


def _summarize_session(
    payload: dict[str, JSONValue],
) -> tuple[dict[str, JSONValue], str | None, tuple[str, ...]]:
    state = _json_object(payload.get("state"), field="state")
    authorization = _json_object(state.get("authorization"), field="state.authorization")
    session_id = _text(authorization.get("session_id"), field="state.authorization.session_id")
    artifact_ids = tuple(
        _text(value, field="state.authorization.artifact_id")
        for value in _json_list(
            authorization.get("artifact_ids"), field="state.authorization.artifact_ids"
        )
    )
    allowed_checks = tuple(
        _text(value, field="state.authorization.allowed_check")
        for value in _json_list(
            authorization.get("allowed_checks"), field="state.authorization.allowed_checks"
        )
    )
    finding_ids = tuple(
        _text(value, field="state.finding_id")
        for value in _json_list(state.get("finding_ids"), field="state.finding_ids")
    )
    bounded_ids, warnings = _bound_ids(finding_ids, label="session findings")
    tool_requests = _json_list(state.get("tool_requests"), field="state.tool_requests")
    tool_results = _json_list(state.get("tool_results"), field="state.tool_results")
    stop = state.get("stop")
    stop_reason: JSONValue = None
    if stop is not None:
        stop_reason = _json_object(stop, field="state.stop").get("reason")
    summary: dict[str, JSONValue] = {
        "session_id": session_id,
        "revision": payload.get("revision"),
        "state_digest": payload.get("state_digest"),
        "phase": state.get("phase"),
        "question": authorization.get("question"),
        "artifact_ids": list(artifact_ids),
        "allowed_checks": list(allowed_checks),
        "budget_usage": state.get("budget_usage"),
        "finding_count": len(finding_ids),
        "finding_ids": list(bounded_ids),
        "tool_request_count": len(tool_requests),
        "tool_result_count": len(tool_results),
        "stop_reason": stop_reason,
        "review": payload.get("review"),
    }
    artifact_id = artifact_ids[0] if len(artifact_ids) == 1 else None
    return summary, artifact_id, warnings


def _bound_ids(values: tuple[str, ...], *, label: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(values) <= MAX_SUMMARY_IDS:
        return values, ()
    omitted = len(values) - MAX_SUMMARY_IDS
    return values[:MAX_SUMMARY_IDS], (
        f"Only the first {MAX_SUMMARY_IDS} {label} were included; {omitted} were omitted.",
    )


def _json_object(value: object, *, field: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{field} must be an object")
    return cast(dict[str, JSONValue], value)


def _json_list(value: object, *, field: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise TypeError(f"{field} must be a list")
    return cast(list[JSONValue], value)


def _text(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{field} must be a non-empty string")
    return value
