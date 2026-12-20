"""Read-only Python inspection services for the future local MCP adapter."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from bayes_demand_fcst.eda.contracts import JSONValue
from bayes_demand_fcst.eda.records import load_run_record
from bayes_demand_fcst.eda.session_service import SessionService, SessionServiceError

from .artifact_inspection import ArtifactInspectionError, inspect_parquet_artifact
from .contracts import (
    McpError,
    McpErrorCode,
    McpResult,
    McpResultStatus,
    ResourceKind,
    make_mcp_result,
)
from .eda_resources import (
    EdaResourceError,
    MAX_EDA_RECORD_FILE_BYTES,
    compact_evidence_record,
    compact_review_record,
)
from .dvc_readonly import (
    DvcCommandError,
    DvcInspection,
    DvcOutputLimitError,
    DvcTimeoutError,
    DvcUnavailableError,
    ReadOnlyDvcInspector,
)
from .paths import PathBoundaryError, ProjectBoundary
from .project_inspection import (
    PipelineDefinition,
    ProjectInspectionError,
    load_pipeline_definition,
    summarize_pipeline_status,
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
        dvc_inspector: ReadOnlyDvcInspector | None = None,
    ) -> None:
        self._boundary = ProjectBoundary(project_root)
        self.project_root = self._boundary.project_root
        self.reports_root = self._boundary.resolve_existing_path(
            reports_root
            if reports_root is not None
            else self.project_root / "reports" / "eda"
        )
        self.sessions_root = self._boundary.resolve_existing_path(
            sessions_root
            if sessions_root is not None
            else self.project_root / "reports" / "eda_sessions"
        )
        self.registry = ResourceRegistry() if registry is None else registry
        self._dvc_inspector = (
            dvc_inspector
            if dvc_inspector is not None
            else ReadOnlyDvcInspector(boundary=self._boundary)
        )

    def inspect_artifact(self, artifact_id: str) -> McpResult:
        """Return bounded metadata for one registered Parquet artifact."""
        registered = self._inspect_static(ResourceKind.ARTIFACT, artifact_id)
        if registered.status is not McpResultStatus.OK:
            return registered
        resource = self.registry.get(ResourceKind.ARTIFACT, artifact_id)
        if resource is None:
            return registered
        relative_path = resource.value.get("relative_path")
        if not isinstance(relative_path, str):
            return self._id_error_result(
                resource_kind=ResourceKind.ARTIFACT,
                resource_id=artifact_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered resource record is invalid.",
            )
        try:
            safe_path = self._boundary.resolve_relative(relative_path)
            metadata, warnings = inspect_parquet_artifact(
                artifact_id,
                safe_path,
                boundary=self._boundary,
                relative_path=relative_path,
            )
        except PathBoundaryError:
            return self._id_error_result(
                resource_kind=ResourceKind.ARTIFACT,
                resource_id=artifact_id,
                code=McpErrorCode.PATH_ESCAPE,
                message="The registered path escapes the project root.",
            )
        except FileNotFoundError:
            return self._id_error_result(
                resource_kind=ResourceKind.ARTIFACT,
                resource_id=artifact_id,
                code=McpErrorCode.RESOURCE_UNAVAILABLE,
                message="The requested resource is unavailable.",
            )
        except (ArtifactInspectionError, OSError, TypeError, ValueError):
            return self._id_error_result(
                resource_kind=ResourceKind.ARTIFACT,
                resource_id=artifact_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered resource record is invalid.",
            )
        return make_mcp_result(
            status=McpResultStatus.WARNING if warnings else McpResultStatus.OK,
            resource_kind=ResourceKind.ARTIFACT,
            resource_id=artifact_id,
            artifact_id=artifact_id,
            value={**resource.value, **metadata},
            evidence=(
                {"source": resource.authority, "resource_id": artifact_id},
                {
                    "source": "bayes_demand_fcst.mcp_core.artifact_inspection",
                    "resource_id": artifact_id,
                },
            ),
            warnings=warnings,
        )

    def get_data_contract(self, contract_id: str) -> McpResult:
        """Return one explicitly registered, versioned data contract."""
        return self._inspect_static(ResourceKind.CONTRACT, contract_id)

    def inspect_check(self, check_id: str) -> McpResult:
        """Return registered check metadata without executing the check."""
        return self._inspect_static(ResourceKind.CHECK, check_id)

    def get_project_overview(self) -> McpResult:
        """Return compact registry metadata without inspecting project state."""
        return make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=ResourceKind.PROJECT,
            resource_id="overview",
            value={
                "schema_version": 1,
                "project": "bayes_demand_fcst",
                "read_only": True,
                "artifact_ids": list(self.registry.list_ids(ResourceKind.ARTIFACT)),
                "contract_ids": list(self.registry.list_ids(ResourceKind.CONTRACT)),
                "check_ids": list(self.registry.list_ids(ResourceKind.CHECK)),
                "pipeline_inspection_ids": list(
                    self.registry.list_ids(ResourceKind.PIPELINE)
                ),
                "report_id_policy": self.registry.policy(ResourceKind.REPORT).to_dict(),
                "session_id_policy": self.registry.policy(ResourceKind.SESSION).to_dict(),
            },
            evidence=(
                {
                    "source": "bayes_demand_fcst.mcp_core.registry.ResourceRegistry",
                    "resource_id": "overview",
                },
            ),
        )

    def get_pipeline_status(self) -> McpResult:
        """Return compact, parsed status for the fixed DVC project."""
        inspection = self.inspect_dvc(DvcInspection.PIPELINE_STATUS)
        if inspection.status is not McpResultStatus.OK:
            return inspection
        raw_output = inspection.value.get("output")
        if not isinstance(raw_output, str):
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=DvcInspection.PIPELINE_STATUS.value,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The DVC inspection record is invalid.",
            )
        try:
            value = summarize_pipeline_status(
                raw_output, definition=self._pipeline_definition()
            )
        except ProjectInspectionError:
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=DvcInspection.PIPELINE_STATUS.value,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The DVC inspection record is invalid.",
            )
        return make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=ResourceKind.PIPELINE,
            resource_id=DvcInspection.PIPELINE_STATUS.value,
            value=value,
            evidence=(
                {
                    "source": "bayes_demand_fcst.mcp_core.dvc_readonly",
                    "resource_id": DvcInspection.PIPELINE_STATUS.value,
                },
            ),
        )

    def plan_affected_stages(self, stage_or_artifact_id: str) -> McpResult:
        """Plan downstream DVC stages without executing or mutating them."""
        invalid = self._invalid_result(ResourceKind.PIPELINE, stage_or_artifact_id)
        if invalid is not None:
            return invalid
        try:
            definition = self._pipeline_definition()
        except ProjectInspectionError:
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=stage_or_artifact_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The DVC pipeline definition is invalid.",
            )

        root_stage: str | None = None
        root_kind = "stage"
        if self.registry.accepts(ResourceKind.ARTIFACT, stage_or_artifact_id):
            resource = self.registry.get(ResourceKind.ARTIFACT, stage_or_artifact_id)
            relative_path = None if resource is None else resource.value.get("relative_path")
            if not isinstance(relative_path, str):
                return self._id_error_result(
                    resource_kind=ResourceKind.PIPELINE,
                    resource_id=stage_or_artifact_id,
                    code=McpErrorCode.INVALID_RESOURCE_RECORD,
                    message="The registered artifact record is invalid.",
                )
            root_stage = definition.stage_for_path(relative_path)
            root_kind = "artifact"
        else:
            root_stage = (
                stage_or_artifact_id
                if definition.stage(stage_or_artifact_id) is not None
                else None
            )
        if root_stage is None:
            if root_kind == "artifact":
                return make_mcp_result(
                    status=McpResultStatus.BLOCKED,
                    resource_kind=ResourceKind.PIPELINE,
                    resource_id=stage_or_artifact_id,
                    value={
                        "stage_or_artifact_id": stage_or_artifact_id,
                        "root_kind": root_kind,
                        "root_stage": None,
                        "affected_stages": [],
                    },
                    unresolved_decisions=(
                        "The registered artifact has no declared DVC producing stage.",
                    ),
                    approval_required=False,
                )
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=stage_or_artifact_id,
                code=McpErrorCode.UNKNOWN_RESOURCE_ID,
                message="The stage or artifact ID is not registered.",
            )

        affected = definition.affected_stages(stage_id=root_stage)
        return make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=ResourceKind.PIPELINE,
            resource_id=stage_or_artifact_id,
            value={
                "stage_or_artifact_id": stage_or_artifact_id,
                "root_kind": root_kind,
                "root_stage": root_stage,
                "affected_stages": list(affected),
                "affected_stage_definitions": [
                    definition.stage(stage_id).to_dict()
                    for stage_id in affected
                    if definition.stage(stage_id) is not None
                ],
            },
            evidence=(
                {
                    "source": "dvc.yaml",
                    "resource_id": stage_or_artifact_id,
                    "root_stage": root_stage,
                },
            ),
        )

    def _pipeline_definition(self) -> PipelineDefinition:
        path = self._boundary.resolve_relative("dvc.yaml")
        return load_pipeline_definition(path)

    def inspect_dvc(self, inspection: DvcInspection) -> McpResult:
        """Run one fixed read-only DVC inspection and return a bounded result."""
        if not isinstance(inspection, DvcInspection):
            raise TypeError("inspection must be a DvcInspection value")
        resource_id = inspection.value
        try:
            result = self._dvc_inspector.inspect(inspection)
        except DvcUnavailableError:
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=resource_id,
                code=McpErrorCode.DEPENDENCY_UNAVAILABLE,
                message="The read-only DVC dependency is unavailable.",
            )
        except DvcTimeoutError:
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=resource_id,
                code=McpErrorCode.SUBPROCESS_TIMEOUT,
                message="The read-only DVC inspection timed out.",
            )
        except DvcOutputLimitError:
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=resource_id,
                code=McpErrorCode.OUTPUT_LIMIT_EXCEEDED,
                message="The read-only DVC inspection exceeded its output limit.",
            )
        except DvcCommandError:
            return self._id_error_result(
                resource_kind=ResourceKind.PIPELINE,
                resource_id=resource_id,
                code=McpErrorCode.SUBPROCESS_FAILED,
                message="The read-only DVC inspection failed.",
            )
        return make_mcp_result(
            status=McpResultStatus.OK,
            resource_kind=ResourceKind.PIPELINE,
            resource_id=resource_id,
            value={
                "inspection": result.inspection.value,
                "exit_code": result.exit_code,
                "output": result.output,
                "output_bytes": result.output_bytes,
            },
            evidence=(
                {
                    "source": "bayes_demand_fcst.mcp_core.dvc_readonly",
                    "resource_id": resource_id,
                },
            ),
        )

    def get_eda_evidence(self, report_id: str) -> McpResult:
        """Return compact deterministic evidence for one Level 1 EDA run."""
        record, error = self._load_report_record(report_id)
        if error is not None:
            return error
        assert record is not None
        try:
            value, artifact_id, references, warnings = compact_evidence_record(
                record, expected_run_id=report_id
            )
        except EdaResourceError:
            return self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered EDA evidence record is invalid.",
            )
        return make_mcp_result(
            status=McpResultStatus.WARNING if warnings else McpResultStatus.OK,
            resource_kind=ResourceKind.REPORT,
            resource_id=report_id,
            artifact_id=artifact_id,
            value=value,
            evidence=references,
            warnings=warnings,
        )

    def get_eda_review(self, report_id: str) -> McpResult:
        """Return separated model interpretation and human review records."""
        record, error = self._load_report_record(report_id)
        if error is not None:
            return error
        assert record is not None
        try:
            value, artifact_id, warnings, unresolved, approval_required = (
                compact_review_record(record, expected_run_id=report_id)
            )
        except EdaResourceError:
            return self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered EDA review record is invalid.",
            )
        review_status = cast(str, value["review_status"])
        status = {
            "reviewed": McpResultStatus.OK,
            "pending_human_review": McpResultStatus.WARNING,
            "not_started": McpResultStatus.BLOCKED,
        }[review_status]
        return make_mcp_result(
            status=status,
            resource_kind=ResourceKind.REPORT,
            resource_id=report_id,
            artifact_id=artifact_id,
            value=value,
            evidence=(
                {
                    "source": "bayes_demand_fcst.eda.records.load_run_record",
                    "resource_id": report_id,
                    "review_status": review_status,
                },
            ),
            warnings=warnings,
            unresolved_decisions=unresolved,
            approval_required=approval_required,
        )

    def _load_report_record(
        self, report_id: str
    ) -> tuple[dict[str, object] | None, McpResult | None]:
        """Load one Level 1 record through the fixed path boundary."""
        invalid = self._invalid_result(ResourceKind.REPORT, report_id)
        if invalid is not None:
            return None, invalid
        if not self.registry.accepts(ResourceKind.REPORT, report_id):
            return None, self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=_INVALID_INPUT_ID,
                code=McpErrorCode.INVALID_RESOURCE_ID,
                message="The requested resource ID is malformed.",
            )
        try:
            run_dir = self._boundary.resolve_child(self.reports_root, report_id)
            for filename in ("evidence.json", "agent_response.json", "human_review.json"):
                path = self._boundary.resolve_existing_path(run_dir / filename)
                if path.exists() and path.stat().st_size > MAX_EDA_RECORD_FILE_BYTES:
                    return None, self._id_error_result(
                        resource_kind=ResourceKind.REPORT,
                        resource_id=report_id,
                        code=McpErrorCode.INVALID_RESOURCE_RECORD,
                        message="The registered EDA record exceeds its file size limit.",
                    )
            record = load_run_record(run_dir)
        except PathBoundaryError:
            return None, self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.PATH_ESCAPE,
                message="The registered path escapes the project root.",
            )
        except (FileNotFoundError, NotADirectoryError, OSError):
            return None, self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.RESOURCE_UNAVAILABLE,
                message="The requested resource is unavailable.",
            )
        except (ValueError, TypeError):
            return None, self._id_error_result(
                resource_kind=ResourceKind.REPORT,
                resource_id=report_id,
                code=McpErrorCode.INVALID_RESOURCE_RECORD,
                message="The registered resource record is invalid.",
            )
        return cast(dict[str, object], record), None

    def inspect_report(self, report_id: str) -> McpResult:
        """Return a compact Level 1 report summary by validated run ID."""
        record, error = self._load_report_record(report_id)
        if error is not None:
            return error
        assert record is not None
        try:
            summary, artifact_id, evidence, warnings = _summarize_report(record)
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
            self._resolve_session_dir(session_id)
        except PathBoundaryError:
            return self._id_error_result(
                resource_kind=ResourceKind.SESSION,
                resource_id=session_id,
                code=McpErrorCode.PATH_ESCAPE,
                message="The registered path escapes the project root.",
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
        session_ids = SessionService(
            project_root=self.project_root,
            sessions_root=self.sessions_root,
        ).list_sessions()
        allowed = []
        for session_id in session_ids:
            try:
                self._resolve_session_dir(session_id)
            except PathBoundaryError:
                continue
            allowed.append(session_id)
        return tuple(allowed)

    def _resolve_session_dir(self, session_id: str) -> Path:
        session_dir = self._boundary.resolve_child(self.sessions_root, session_id)
        history_dir = self._boundary.resolve_existing_path(session_dir / "history")
        for event_path in history_dir.glob("*.json"):
            self._boundary.resolve_existing_path(event_path)
        return session_dir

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
        if resource_kind is ResourceKind.ARTIFACT:
            relative_path = resource.value.get("relative_path")
            if not isinstance(relative_path, str):
                return self._id_error_result(
                    resource_kind=resource_kind,
                    resource_id=resource_id,
                    code=McpErrorCode.INVALID_RESOURCE_RECORD,
                    message="The registered resource record is invalid.",
                )
            try:
                self._boundary.resolve_relative(relative_path)
            except PathBoundaryError:
                return self._id_error_result(
                    resource_kind=resource_kind,
                    resource_id=resource_id,
                    code=McpErrorCode.PATH_ESCAPE,
                    message="The registered path escapes the project root.",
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
            if code
            in {
                McpErrorCode.INVALID_RESOURCE_ID,
                McpErrorCode.INVALID_RESOURCE_RECORD,
                McpErrorCode.PATH_ESCAPE,
                McpErrorCode.SUBPROCESS_TIMEOUT,
                McpErrorCode.OUTPUT_LIMIT_EXCEEDED,
                McpErrorCode.SUBPROCESS_FAILED,
            }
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
    sampling_summary = dict(sampling)
    selected_files = _json_list(
        sampling_summary.pop("selected_files", []),
        field="evidence.sampling.selected_files",
    )
    sampling_summary["selected_file_count"] = len(selected_files)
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
        "sampling": sampling_summary,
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
