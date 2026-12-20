"""Local stdio MCP adapter over the authoritative direct Python services."""

from __future__ import annotations

import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from bayes_demand_fcst.mcp_core.service import DirectInspectionService

SERVER_NAME = "bayes-demand-fcst-read-only"
SERVER_TITLE = "Bayes Demand Forecast Read-Only"
SERVER_VERSION = "0.1.0"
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
    server = MCPServer(
        name=SERVER_NAME,
        title=SERVER_TITLE,
        description=(
            "Local read-only discovery surface for registered Bayes demand "
            "forecast artifacts, contracts, and bounded inspections."
        ),
        instructions=(
            "Use only registered project IDs. Treat returned deterministic fields as "
            "evidence, do not infer mutations, and request human approval for all "
            "scientific or data changes."
        ),
        version=SERVER_VERSION,
        log_level="WARNING",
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

    @server.resource(
        "project://overview",
        name="Bayes demand forecast project overview",
        title="Project overview",
        description="Compact versioned registry and capability metadata.",
        mime_type="application/json",
    )
    def project_overview() -> str:
        return json.dumps(
            service.get_project_overview().to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )

    return server


def main() -> None:
    """Run the fixed local stdio server from the configured project directory."""
    create_server(Path.cwd()).run(transport="stdio")
