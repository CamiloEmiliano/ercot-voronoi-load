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
TOOL_CALLS = (
    ("get_project_overview", {}),
    ("get_pipeline_status", {}),
    ("get_data_contract", {"contract_id": "weather_station_hourly_v1"}),
    ("inspect_artifact", {"artifact_id": "eda_panel_fixture"}),
    ("plan_affected_stages", {"stage_or_artifact_id": "build_station_metadata"}),
)


async def _round_trip() -> None:
    params = StdioServerParameters(
        command=str(PROJECT_ROOT / ".venv" / "bin" / "python"),
        args=["-m", "bayes_demand_fcst.mcp_server"],
        cwd=PROJECT_ROOT,
    )
    direct_service = DirectInspectionService(project_root=PROJECT_ROOT)
    direct_results = {
        "get_project_overview": direct_service.get_project_overview().to_dict(),
        "get_pipeline_status": direct_service.get_pipeline_status().to_dict(),
        "get_data_contract": direct_service.get_data_contract(
            "weather_station_hourly_v1"
        ).to_dict(),
        "inspect_artifact": direct_service.inspect_artifact(
            "eda_panel_fixture"
        ).to_dict(),
        "plan_affected_stages": direct_service.plan_affected_stages(
            "build_station_metadata"
        ).to_dict(),
    }

    with tempfile.TemporaryFile(mode="w+") as errors:
        async with stdio_client(params, errlog=errors) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                initialized = await session.initialize()
                tools = await session.list_tools()
                resources = await session.list_resources()

                assert initialized.server_info.name == SERVER_NAME
                assert initialized.server_info.version == SERVER_VERSION
                assert [tool.name for tool in tools.tools] == [
                    tool_name for tool_name, _ in TOOL_CALLS
                ]
                for tool in tools.tools:
                    annotations = tool.annotations
                    assert annotations is not None
                    assert annotations.read_only_hint is True
                    assert annotations.destructive_hint is False
                    assert annotations.idempotent_hint is True
                    assert annotations.open_world_hint is False
                assert str(resources.resources[0].uri) == "project://overview"

                for tool_name, arguments in TOOL_CALLS:
                    tool_result = await session.call_tool(tool_name, arguments)
                    assert not tool_result.is_error
                    assert tool_result.structured_content == direct_results[tool_name]

                unknown_contract = await session.call_tool(
                    "get_data_contract", {"contract_id": "unknown_contract"}
                )
                assert not unknown_contract.is_error
                assert unknown_contract.structured_content == direct_service.get_data_contract(
                    "unknown_contract"
                ).to_dict()

                resource_result = await session.read_resource("project://overview")
                assert len(resource_result.contents) == 1
                content = resource_result.contents[0]
                assert getattr(content, "mime_type", None) == "application/json"
                assert json.loads(content.text) == direct_results["get_project_overview"]

        errors.seek(0)
        assert errors.read() == ""


def test_stdio_server_discovers_and_round_trips_stage4_inspections() -> None:
    asyncio.run(_round_trip())


def test_server_factory_exposes_five_read_only_tools_and_one_resource() -> None:
    server = create_server(PROJECT_ROOT)

    assert server.name == SERVER_NAME
    assert server.version == SERVER_VERSION
    assert [tool.name for tool in server._tool_manager.list_tools()] == [
        tool_name for tool_name, _ in TOOL_CALLS
    ]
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
