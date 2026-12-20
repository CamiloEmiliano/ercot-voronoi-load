import asyncio
import json
from pathlib import Path
import tempfile

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from bayes_demand_fcst.mcp_core.contracts import ResourceKind
from bayes_demand_fcst.mcp_core.service import DirectInspectionService
from bayes_demand_fcst.mcp_server import SERVER_NAME, SERVER_VERSION, create_server

PROJECT_ROOT = Path(__file__).parents[1]


async def _round_trip() -> None:
    params = StdioServerParameters(
        command=str(PROJECT_ROOT / ".venv" / "bin" / "python"),
        args=["-m", "bayes_demand_fcst.mcp_server"],
        cwd=PROJECT_ROOT,
    )
    with tempfile.TemporaryFile(mode="w+") as errors:
        async with stdio_client(params, errlog=errors) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                initialized = await session.initialize()
                tools = await session.list_tools()
                resources = await session.list_resources()

                assert initialized.server_info.name == SERVER_NAME
                assert initialized.server_info.version == SERVER_VERSION
                assert [tool.name for tool in tools.tools] == ["get_project_overview"]
                annotations = tools.tools[0].annotations
                assert annotations is not None
                assert annotations.read_only_hint is True
                assert annotations.destructive_hint is False
                assert annotations.idempotent_hint is True
                assert annotations.open_world_hint is False
                assert str(resources.resources[0].uri) == "project://overview"

                direct = DirectInspectionService(
                    project_root=PROJECT_ROOT
                ).get_project_overview()
                tool_result = await session.call_tool("get_project_overview")
                assert not tool_result.is_error
                assert tool_result.structured_content == direct.to_dict()

                resource_result = await session.read_resource("project://overview")
                assert len(resource_result.contents) == 1
                content = resource_result.contents[0]
                assert getattr(content, "mime_type", None) == "application/json"
                assert json.loads(content.text) == direct.to_dict()

        errors.seek(0)
        assert errors.read() == ""


def test_stdio_server_discovers_and_round_trips_read_only_overview() -> None:
    asyncio.run(_round_trip())


def test_server_factory_exposes_only_one_tool_and_one_resource() -> None:
    server = create_server(PROJECT_ROOT)

    assert server.name == SERVER_NAME
    assert server.version == SERVER_VERSION
    assert len(server._tool_manager.list_tools()) == 1
    assert len(server._resource_manager.list_resources()) == 1


def test_overview_contract_has_only_registered_static_ids() -> None:
    result = DirectInspectionService(project_root=PROJECT_ROOT).get_project_overview()

    assert result.resource_kind is ResourceKind.PROJECT
    assert result.resource_id == "overview"
    assert result.value["read_only"] is True
    assert result.value["pipeline_inspection_ids"] == [
        "pipeline_status",
        "pipeline_dag",
    ]
