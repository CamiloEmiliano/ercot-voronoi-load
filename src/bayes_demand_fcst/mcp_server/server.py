"""Local stdio MCP adapter over the authoritative direct Python services."""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from bayes_demand_fcst.mcp_core.contracts import McpResult
from bayes_demand_fcst.mcp_core.paths import ProjectBoundary
from bayes_demand_fcst.mcp_core.service import DirectInspectionService
from bayes_demand_fcst.mcp_server.audit import InvocationAuditMiddleware, InvocationAuditRecorder

SERVER_NAME = "bayes-demand-fcst-read-only"
SERVER_TITLE = "Bayes Demand Forecast Read-Only"
SERVER_VERSION = "0.1.0"
AUTHORIZATION_CHECK_ANNOTATIONS = ToolAnnotations(
    title="Authorized session check",
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=False,
)

READ_ONLY_ANNOTATIONS = ToolAnnotations(
    title="Read-only project inspection",
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def create_server(project_root: Path) -> MCPServer:
    """Create one stdio-capable server fixed to an existing project root."""
    service = DirectInspectionService(project_root=project_root)
    audit_middleware = InvocationAuditMiddleware(
        InvocationAuditRecorder(boundary=ProjectBoundary(project_root))
    )
    server = MCPServer(
        name=SERVER_NAME,
        title=SERVER_TITLE,
        description=(
            "Local read-only discovery surface for registered Bayes demand "
            "forecast artifacts, contracts, and bounded inspections."
        ),
        instructions=(
            "Use only registered project IDs. Treat returned deterministic fields as "
            "evidence, distinguish model interpretation from human review, and do not "
            "infer or execute approvals or data changes."
        ),
        version=SERVER_VERSION,
        log_level="WARNING",
        middleware=(audit_middleware,),
    )

    @server.tool(
        name="get_project_overview",
        title="Get project overview",
        description=(
            "Return registered IDs and read-only capability metadata without "
            "running a pipeline check."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def get_project_overview() -> dict[str, object]:
        return service.get_project_overview().to_dict()

    @server.tool(
        name="get_pipeline_status",
        title="Get pipeline status",
        description=(
            "Return compact, parsed DVC status through the fixed read-only "
            "subprocess boundary."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def get_pipeline_status() -> dict[str, object]:
        return service.get_pipeline_status().to_dict()

    @server.tool(
        name="get_data_contract",
        title="Get data contract",
        description="Return one explicitly registered, versioned data contract.",
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def get_data_contract(contract_id: str) -> dict[str, object]:
        return service.get_data_contract(contract_id).to_dict()

    @server.tool(
        name="inspect_artifact",
        title="Inspect registered artifact",
        description=(
            "Return bounded Parquet metadata for one allowlisted artifact ID "
            "without loading row values."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def inspect_artifact(artifact_id: str) -> dict[str, object]:
        return service.inspect_artifact(artifact_id).to_dict()

    @server.tool(
        name="plan_affected_stages",
        title="Plan affected stages",
        description=(
            "Report downstream DVC stages for a registered stage or artifact ID "
            "without invoking reproduction."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def plan_affected_stages(stage_or_artifact_id: str) -> dict[str, object]:
        return service.plan_affected_stages(stage_or_artifact_id).to_dict()

    @server.tool(
        name="get_eda_evidence",
        title="Get EDA evidence",
        description=(
            "Return compact deterministic findings and sampling metadata for one "
            "persisted Level 1 EDA run."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def get_eda_evidence(run_id: str) -> dict[str, object]:
        return service.get_eda_evidence(run_id).to_dict()

    @server.tool(
        name="get_eda_review",
        title="Get EDA review",
        description=(
            "Return separately labeled model interpretation and immutable human "
            "review for one Level 1 EDA run."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def get_eda_review(run_id: str) -> dict[str, object]:
        return service.get_eda_review(run_id).to_dict()

    @server.tool(
        name="run_registered_readonly_check",
        title="Run registered read-only check",
        description=(
            "Run one registered check only through an existing human-authorized "
            "Level 2 session and its immutable revision/budget contract."
        ),
        annotations=AUTHORIZATION_CHECK_ANNOTATIONS,
        structured_output=True,
    )
    def run_registered_readonly_check(
        session_id: str,
        expected_revision: int,
        check_id: str,
        artifact_id: str,
        parameters: dict[str, object],
    ) -> dict[str, object]:
        return service.run_registered_readonly_check(
            session_id=session_id,
            expected_revision=expected_revision,
            check_id=check_id,
            artifact_id=artifact_id,
            parameters=parameters,
        ).to_dict()

    @server.resource(
        "project://overview",
        name="Bayes demand forecast project overview",
        title="Project overview",
        description="Compact versioned registry and capability metadata.",
        mime_type="application/json",
    )
    def project_overview() -> str:
        return _resource_json(service.get_project_overview())

    @server.resource(
        "project://eda/runs/{run_id}/evidence",
        name="Level 1 EDA evidence",
        title="EDA evidence",
        description="Compact deterministic evidence for one persisted EDA run.",
        mime_type="application/json",
    )
    def eda_evidence(run_id: str) -> str:
        return _resource_json(service.get_eda_evidence(run_id))

    @server.resource(
        "project://eda/runs/{run_id}/review",
        name="Level 1 EDA review",
        title="EDA model interpretation and human review",
        description="Separated model interpretation and human review records.",
        mime_type="application/json",
    )
    def eda_review(run_id: str) -> str:
        return _resource_json(service.get_eda_review(run_id))

    @server.resource(
        "project://eda/checks/{check_id}",
        name="Registered read-only check metadata",
        title="Registered check metadata",
        description="Parameter, artifact, budget, and interpretation limits for one check.",
        mime_type="application/json",
    )
    def eda_check(check_id: str) -> str:
        return _resource_json(service.inspect_check(check_id))

    return server


def _resource_json(result: McpResult) -> str:
    return json.dumps(
        result.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def main() -> None:
    """Run the fixed local stdio server from the configured project directory."""
    create_server(Path.cwd()).run(transport="stdio")
