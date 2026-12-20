import asyncio
import shutil
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError

from bayes_demand_fcst.eda import (
    AgentFact,
    AgentResponse,
    HumanDecision,
    HumanDisposition,
    HumanReview,
    ProposedFollowUp,
    make_run_id,
    profile_parquet_artifact,
    save_agent_response,
    save_evidence_record,
    save_human_review,
    initialize_deterministic_fixture_investigation,
)
from bayes_demand_fcst.eda.session_service import SessionService
from bayes_demand_fcst.mcp_core.contracts import ResourceKind
from bayes_demand_fcst.mcp_core.paths import ProjectBoundary
from bayes_demand_fcst.mcp_core.service import DirectInspectionService
from bayes_demand_fcst.mcp_server import SERVER_NAME, SERVER_VERSION, create_server
from bayes_demand_fcst.mcp_server.audit import InvocationAuditRecorder

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"
TOOL_CALLS = (
    ("get_project_overview", {}),
    ("get_pipeline_status", {}),
    ("get_data_contract", {"contract_id": "weather_station_hourly_v1"}),
    ("inspect_artifact", {"artifact_id": "eda_panel_fixture"}),
    ("plan_affected_stages", {"stage_or_artifact_id": "build_station_metadata"}),
)
ALL_TOOL_NAMES = (
    *(name for name, _ in TOOL_CALLS),
    "get_eda_evidence",
    "get_eda_review",
    "run_registered_readonly_check",
)
RESOURCE_TEMPLATES = (
    "project://eda/runs/{run_id}/evidence",
    "project://eda/runs/{run_id}/review",
    "project://eda/checks/{check_id}",
)


def _server_params(project_root: Path) -> StdioServerParameters:
    return StdioServerParameters(
        command=str(PROJECT_ROOT / ".venv" / "bin" / "python"),
        args=["-m", "bayes_demand_fcst.mcp_server"],
        cwd=project_root,
        env={"PYTHONPATH": str(PROJECT_ROOT / "src")},
    )


def _persist_run(project_root: Path) -> tuple[DirectInspectionService, str]:
    service = DirectInspectionService(project_root=project_root)
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage5-stdio")
    run_dir = save_evidence_record(
        service.reports_root,
        bundle,
        code_revision="stage5-stdio",
        run_id=run_id,
    )
    finding_id = bundle.findings[0].finding_id
    save_agent_response(
        run_dir,
        AgentResponse(
            run_id=run_id,
            artifact_id="eda_panel_fixture",
            facts=(
                AgentFact(
                    statement="The persisted fixture contains deterministic findings.",
                    finding_ids=(finding_id,),
                ),
            ),
            hypotheses=(),
            risks=(),
            proposed_followups=(
                ProposedFollowUp(
                    proposal_id="proposal_gap_inspection",
                    check_id="inspect_timestamp_gaps",
                    parameters={"max_gap_hours": 6},
                    rationale="The registered follow-up is bounded and evidence-linked.",
                    finding_ids=(finding_id,),
                ),
            ),
            stop_rationale="One bounded follow-up is sufficient.",
        ),
    )
    save_human_review(
        run_dir,
        HumanReview(
            run_id=run_id,
            reviewer="fixture-reviewer",
            reviewed_at_utc=datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
            decisions=(
                HumanDecision(
                    proposal_id="proposal_gap_inspection",
                    disposition=HumanDisposition.APPROVE,
                    rationale="The proposal is bounded and evidence-linked.",
                ),
            ),
        ),
    )
    return service, run_id


def _project_with_fake_dvc(tmp_path: Path) -> Path:
    project_root = tmp_path / "project"
    project_root.mkdir()
    shutil.copyfile(PROJECT_ROOT / "dvc.yaml", project_root / "dvc.yaml")
    fixture = project_root / "tests" / "fixtures" / "eda_panel.parquet"
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE_PATH, fixture)
    executable = project_root / ".venv" / "bin" / "dvc"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "if sys.argv[1] == 'status':\n"
        "    print('{}')\n"
        "elif sys.argv[1] == 'dag':\n"
        "    print('flowchart TD')\n"
        "else:\n"
        "    raise SystemExit(2)\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    return project_root

async def _project_round_trip(project_root: Path) -> None:
    direct_service = DirectInspectionService(project_root=project_root)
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
        async with stdio_client(_server_params(project_root), errlog=errors) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                initialized = await session.initialize()
                tools = await session.list_tools()
                resources = await session.list_resources()
                templates = await session.list_resource_templates()

                assert initialized.server_info.name == SERVER_NAME
                assert initialized.server_info.version == SERVER_VERSION
                assert [tool.name for tool in tools.tools] == list(ALL_TOOL_NAMES)
                assert [template.uri_template for template in templates.resource_templates] == list(
                    RESOURCE_TEMPLATES
                )
                for tool in tools.tools:
                    annotations = tool.annotations
                    assert annotations is not None
                    if tool.name == "run_registered_readonly_check":
                        assert annotations.read_only_hint is False
                        assert annotations.idempotent_hint is False
                    else:
                        assert annotations.read_only_hint is True
                        assert annotations.idempotent_hint is True
                    assert annotations.destructive_hint is False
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
                content = resource_result.contents[0]
                assert json.loads(content.text) == direct_results["get_project_overview"]

        recorder = InvocationAuditRecorder(boundary=ProjectBoundary(project_root))
        records = recorder.read_records()
        assert len(records) == 14
        assert [record["phase"] for record in records] == [
            phase for _ in range(7) for phase in ("started", "completed")
        ]
        assert all(record["method"] in {"tools/call", "resources/read"} for record in records)
        assert all(record["response_bytes"] >= 0 for record in records[1::2])
        assert any(record["target"] == "get_pipeline_status" for record in records)
        assert any(record["target"] == "project_overview" for record in records)
        unavailable = [
            record
            for record in records
            if record.get("phase") == "completed"
            and record.get("result_status") == "unavailable"
        ]
        assert len(unavailable) == 1
        assert unavailable[0]["error_code"] == "unknown_resource_id"
        encoded = "\n".join(json.dumps(record, sort_keys=True) for record in records)
        assert "unknown_contract" not in encoded

        errors.seek(0)
        assert errors.read() == ""


async def _eda_resource_round_trip(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    direct_service, run_id = _persist_run(project_root)
    evidence_result = direct_service.get_eda_evidence(run_id).to_dict()
    review_result = direct_service.get_eda_review(run_id).to_dict()
    check_result = direct_service.inspect_check("inspect_timestamp_gaps").to_dict()

    with tempfile.TemporaryFile(mode="w+") as errors:
        async with stdio_client(_server_params(project_root), errlog=errors) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                for tool_name, expected in (
                    ("get_eda_evidence", evidence_result),
                    ("get_eda_review", review_result),
                ):
                    result = await session.call_tool(tool_name, {"run_id": run_id})
                    assert not result.is_error
                    assert result.structured_content == expected

                for uri, expected in (
                    (
                        f"project://eda/runs/{run_id}/evidence",
                        evidence_result,
                    ),
                    (
                        f"project://eda/runs/{run_id}/review",
                        review_result,
                    ),
                    (
                        "project://eda/checks/inspect_timestamp_gaps",
                        check_result,
                    ),
                ):
                    result = await session.read_resource(uri)
                    assert len(result.contents) == 1
                    content = result.contents[0]
                    assert getattr(content, "mime_type", None) == "application/json"
                    assert json.loads(content.text) == expected

        recorder = InvocationAuditRecorder(boundary=ProjectBoundary(project_root))
        records = recorder.read_records()
        assert len(records) == 10
        assert [record["phase"] for record in records] == [
            phase for _ in range(5) for phase in ("started", "completed")
        ]
        assert all(record.get("result_status") == "ok" for record in records[1::2])
        encoded = "\n".join(json.dumps(record, sort_keys=True) for record in records)
        assert run_id in encoded
        assert str(project_root) not in encoded
        assert "selected_files" not in encoded

        errors.seek(0)
        assert errors.read() == ""


async def _adversarial_protocol_round_trip(tmp_path: Path) -> None:
    project_root = _project_with_fake_dvc(tmp_path)
    executable = project_root / ".venv" / "bin" / "dvc"
    outside = tmp_path / "outside.parquet"
    artifact = project_root / "tests" / "fixtures" / "eda_panel.parquet"
    outside.write_bytes(artifact.read_bytes())
    attempted_path = "../../super-secret-artifact"
    unknown_tool = "super_secret_tool_name"
    extra_secret = "super-secret-extra-field-value"

    with tempfile.TemporaryFile(mode="w+") as errors:
        async with stdio_client(_server_params(project_root), errlog=errors) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                executable.write_text(
                    "#!/usr/bin/env python3\n"
                    "import sys\n"
                    "sys.stdout.write('x' * 1100000)\n",
                    encoding="utf-8",
                )
                executable.chmod(0o700)
                oversized = await session.call_tool("get_pipeline_status", {})
                assert not oversized.is_error
                assert oversized.structured_content["status"] == "error"
                assert oversized.structured_content["error"]["code"] == (
                    "output_limit_exceeded"
                )

                executable.unlink()
                unavailable = await session.call_tool("get_pipeline_status", {})
                assert not unavailable.is_error
                assert unavailable.structured_content["status"] == "unavailable"
                assert unavailable.structured_content["error"]["code"] == (
                    "dependency_unavailable"
                )

                traversal = await session.call_tool(
                    "inspect_artifact", {"artifact_id": attempted_path}
                )
                assert not traversal.is_error
                assert traversal.structured_content["status"] == "error"
                assert traversal.structured_content["error"]["code"] == (
                    "invalid_resource_id"
                )

                artifact.unlink()
                artifact.symlink_to(outside)
                escaped = await session.call_tool(
                    "inspect_artifact", {"artifact_id": "eda_panel_fixture"}
                )
                assert not escaped.is_error
                assert escaped.structured_content["status"] == "error"
                assert escaped.structured_content["error"]["code"] == "path_escape"

                with pytest.raises(MCPError) as malformed_error:
                    await session.call_tool(
                        "get_data_contract",
                        {
                            "contract_id": "weather_station_hourly_v1",
                            "python_code": extra_secret,
                        },
                    )
                assert malformed_error.value.code == -32602

                unknown = await session.call_tool(unknown_tool, {})
                assert unknown.is_error

        errors.seek(0)
        assert errors.read() == ""

    recorder = InvocationAuditRecorder(boundary=ProjectBoundary(project_root))
    records = recorder.read_records()
    assert len(records) == 12
    completed = records[1::2]
    assert completed[0]["result_status"] == "error"
    assert completed[0]["error_code"] == "output_limit_exceeded"
    assert completed[1]["result_status"] == "unavailable"
    assert completed[1]["error_code"] == "dependency_unavailable"
    assert completed[2]["error_code"] == "invalid_resource_id"
    assert completed[3]["error_code"] == "path_escape"
    assert completed[4]["error_code"] == "-32602"
    assert completed[5]["target"] == "unknown_tool"
    encoded = "\n".join(json.dumps(record, sort_keys=True) for record in records)
    assert attempted_path not in encoded
    assert extra_secret not in encoded
    assert unknown_tool not in encoded
    assert str(tmp_path) not in encoded


def test_stdio_server_audits_adversarial_inputs_without_secret_values(
    tmp_path: Path,
) -> None:
    asyncio.run(_adversarial_protocol_round_trip(tmp_path))

def test_stdio_server_discovers_and_round_trips_project_inspections(tmp_path: Path) -> None:
    asyncio.run(_project_round_trip(_project_with_fake_dvc(tmp_path)))


def _persist_session(project_root: Path):
    fixture = project_root / "tests" / "fixtures" / "eda_panel.parquet"
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE_PATH, fixture)
    service = SessionService(
        project_root=project_root,
        sessions_root=project_root / "reports" / "eda_sessions",
    )
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    return service, service.create(state), fixture


def _check_arguments(started):
    return {
        "session_id": started.state.authorization.session_id,
        "expected_revision": started.revision,
        "check_id": "inspect_timestamp_gaps",
        "artifact_id": "eda_panel_fixture",
        "parameters": {"max_gap_hours": 2},
    }


async def _session_check_round_trip(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    session_service, started, fixture = _persist_session(project_root)
    direct_service = DirectInspectionService(project_root=project_root)
    session_dir = session_service.sessions_root / started.state.authorization.session_id
    pristine = tmp_path / "pristine-session"
    shutil.copytree(session_dir, pristine)
    expected = direct_service.run_registered_readonly_check(
        **_check_arguments(started)
    ).to_dict()

    shutil.rmtree(session_dir)
    shutil.copytree(pristine, session_dir)
    lock_dir = session_service.sessions_root / ".locks"
    if lock_dir.exists():
        shutil.rmtree(lock_dir)
    before_artifact = (fixture.read_bytes(), fixture.stat().st_mtime_ns)

    with tempfile.TemporaryFile(mode="w+") as errors:
        async with stdio_client(_server_params(project_root), errlog=errors) as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                arguments = _check_arguments(started)
                denied = await session.call_tool(
                    "run_registered_readonly_check",
                    {
                        **arguments,
                        "check_id": "summarize_temperature_bands",
                        "parameters": {
                            "value_column": "tmpf_regional",
                            "band_width_f": 5,
                        },
                    },
                )
                assert not denied.is_error
                denied_result = denied.structured_content
                assert denied_result["status"] == "blocked"
                assert denied_result["error"]["code"] == "session_check_unauthorized"
                assert session_service.observe_snapshot(
                    started.state.authorization.session_id
                ).revision == started.revision

                actual = await session.call_tool(
                    "run_registered_readonly_check", arguments
                )
                assert not actual.is_error
                assert actual.structured_content == expected

                stale = await session.call_tool(
                    "run_registered_readonly_check", arguments
                )
                assert not stale.is_error
                assert stale.structured_content["status"] == "blocked"
                assert stale.structured_content["error"]["code"] == "session_conflict"

        errors.seek(0)
        assert errors.read() == ""

    completed = session_service.observe_snapshot(started.state.authorization.session_id)
    assert completed.revision == started.revision + 1
    assert len(completed.state.tool_requests) == 1
    assert len(completed.state.tool_results) == 1
    assert (fixture.read_bytes(), fixture.stat().st_mtime_ns) == before_artifact
    recorder = InvocationAuditRecorder(boundary=ProjectBoundary(project_root))
    records = recorder.read_records()
    assert len(records) == 6
    completed_records = records[1::2]
    assert [record["result_status"] for record in completed_records] == [
        "blocked",
        "ok",
        "blocked",
    ]
    assert [record["error_code"] for record in completed_records] == [
        "session_check_unauthorized",
        None,
        "session_conflict",
    ]
    encoded = "\n".join(json.dumps(record, sort_keys=True) for record in records)
    assert started.state.authorization.session_id not in encoded
    assert str(project_root) not in encoded
    assert "eda_panel_fixture" in encoded
    assert "inspect_timestamp_gaps" in encoded


def test_stdio_server_round_trips_authorized_level2_check(tmp_path: Path) -> None:
    asyncio.run(_session_check_round_trip(tmp_path))

def test_stdio_server_round_trips_eda_tools_and_resources(tmp_path: Path) -> None:
    asyncio.run(_eda_resource_round_trip(tmp_path))


def test_server_factory_exposes_stage6_tools_and_resources() -> None:
    server = create_server(PROJECT_ROOT)

    assert server.name == SERVER_NAME
    assert server.version == SERVER_VERSION
    assert [tool.name for tool in server._tool_manager.list_tools()] == list(ALL_TOOL_NAMES)
    session_tool = next(
        tool
        for tool in server._tool_manager.list_tools()
        if tool.name == "run_registered_readonly_check"
    )
    assert set(session_tool.parameters["properties"]) == {
        "session_id",
        "expected_revision",
        "check_id",
        "artifact_id",
        "parameters",
    }
    assert set(session_tool.parameters["required"]) == {
        "session_id",
        "expected_revision",
        "check_id",
        "artifact_id",
        "parameters",
    }
    assert len(server._resource_manager.list_resources()) == 1
    assert [template.uri_template for template in server._resource_manager.list_templates()] == list(
        RESOURCE_TEMPLATES
    )


def test_overview_contract_has_only_registered_static_ids() -> None:
    result = DirectInspectionService(project_root=PROJECT_ROOT).get_project_overview()

    assert result.resource_kind is ResourceKind.PROJECT
    assert result.resource_id == "overview"
    assert result.value["read_only"] is True
    assert result.value["pipeline_inspection_ids"] == [
        "pipeline_status",
        "pipeline_dag",
    ]
