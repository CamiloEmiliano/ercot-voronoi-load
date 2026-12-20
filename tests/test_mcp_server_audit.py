import asyncio
from pathlib import Path
import json
from types import SimpleNamespace
from typing import cast

import pytest

pytest.importorskip("mcp")

from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError

from bayes_demand_fcst.mcp_core.paths import ProjectBoundary
from bayes_demand_fcst.mcp_server.audit import (
    InvocationAuditError,
    InvocationAuditMiddleware,
    InvocationAuditRecord,
    InvocationAuditRecorder,
)


def _recorder(tmp_path: Path, **kwargs) -> InvocationAuditRecorder:
    return InvocationAuditRecorder(
        boundary=ProjectBoundary(tmp_path),
        audit_root=tmp_path / "reports" / "mcp_audit",
        **kwargs,
    )


def _context(params: dict[str, object]) -> ServerRequestContext:
    return cast(
        ServerRequestContext,
        SimpleNamespace(
            method="tools/call",
            params=params,
            request_id="request-1",
        ),
    )


def test_audit_recorder_rotates_bounded_segments(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path, max_file_bytes=1_200, max_record_bytes=800)

    for index in range(8):
        recorder.append(
            InvocationAuditRecord(
                schema_version=1,
                invocation_id=f"mcp_audit_{index:016x}",
                phase="completed",
                timestamp_utc=f"2026-12-20T00:00:{index:02d}+00:00",
                method="tools/call",
                target="inspect_artifact",
                argument_fields=("artifact_id",),
                parameter_fields=(),
                reference_ids=(("artifact_id", "eda_panel_fixture"),),
                result_status="ok",
                error_code=None,
                duration_ms=index,
                response_bytes=100,
            )
        )

    current = recorder.audit_root / "invocations.jsonl"
    previous = recorder.audit_root / "invocations.1.jsonl"
    assert current.exists()
    assert previous.exists()
    assert current.stat().st_size <= 1_200
    assert previous.stat().st_size <= 1_200
    records = recorder.read_records()
    assert len(records) >= 4
    assert len(records) < 8


def test_audit_middleware_never_persists_raw_argument_values(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    middleware = InvocationAuditMiddleware(recorder)
    secret = "super-secret-password-value"
    context = _context(
        {
            "name": "run_registered_readonly_check",
            "arguments": {
                "session_id": "eda_session_fixture_v1",
                "expected_revision": 1,
                "check_id": "inspect_timestamp_gaps",
                "artifact_id": "eda_panel_fixture",
                "parameters": {
                    "max_gap_hours": 2,
                    "unexpected_secret": secret,
                },
            },
        }
    )

    async def invoke() -> None:
        result = await middleware(
            context,
            lambda _: asyncio.sleep(0, result={"structuredContent": {"status": "ok"}}),
        )
        assert result["structuredContent"]["status"] == "ok"

    asyncio.run(invoke())

    encoded = "\n".join(
        json.dumps(record, sort_keys=True) for record in recorder.read_records()
    )
    assert secret not in encoded
    assert "eda_session_fixture_v1" not in encoded
    assert "session_id" in encoded
    assert "eda_panel_fixture" in encoded
    assert "unexpected_secret" not in encoded
    records = recorder.read_records()
    assert [record["phase"] for record in records] == ["started", "completed"]
    assert records[0]["invocation_id"] == records[1]["invocation_id"]
    assert records[1]["result_status"] == "ok"


def test_audit_middleware_fails_closed_before_handler_when_write_unavailable(
    tmp_path: Path,
) -> None:
    class FailingRecorder(InvocationAuditRecorder):
        def __init__(self) -> None:
            pass

        def append(self, record: InvocationAuditRecord) -> None:
            raise InvocationAuditError("unavailable")

    middleware = InvocationAuditMiddleware(FailingRecorder())
    called = False

    async def invoke() -> None:
        nonlocal called

        async def next_handler(_):
            nonlocal called
            called = True
            return {"ok": True}

        with pytest.raises(MCPError, match="audit is unavailable"):
            await middleware(
                _context(
                    {
                        "name": "get_data_contract",
                        "arguments": {"contract_id": "weather_station_hourly_v1"},
                    }
                ),
                next_handler,
            )

    asyncio.run(invoke())
    assert called is False


def test_audit_recorder_rejects_symlinked_file_escape(tmp_path: Path) -> None:
    root = tmp_path / "reports" / "mcp_audit"
    root.mkdir(parents=True)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("", encoding="utf-8")
    (root / "invocations.jsonl").symlink_to(outside)
    recorder = _recorder(tmp_path)
    record = InvocationAuditRecord(
        schema_version=1,
        invocation_id="mcp_audit_0123456789abcdef",
        phase="started",
        timestamp_utc="2026-12-20T00:00:00+00:00",
        method="tools/call",
        target="get_project_overview",
        argument_fields=(),
        parameter_fields=(),
        reference_ids=(),
        result_status=None,
        error_code=None,
        duration_ms=0,
        response_bytes=0,
    )

    with pytest.raises(InvocationAuditError):
        recorder.append(record)
    assert outside.read_text(encoding="utf-8") == ""
def test_audit_middleware_rejects_extra_tool_fields_before_handler(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    middleware = InvocationAuditMiddleware(recorder)
    secret = "super-secret-python-code"
    context = _context(
        {
            "name": "get_data_contract",
            "arguments": {
                "contract_id": "weather_station_hourly_v1",
                "python_code": secret,
            },
        }
    )
    called = False

    async def invoke() -> None:
        nonlocal called

        async def next_handler(_):
            nonlocal called
            called = True
            return {"status": "ok"}

        with pytest.raises(MCPError) as error:
            await middleware(context, next_handler)
        assert error.value.code == -32602

    asyncio.run(invoke())

    records = recorder.read_records()
    assert called is False
    assert [record["phase"] for record in records] == ["started", "failed"]
    assert records[1]["error_code"] == "-32602"
    encoded = "\n".join(json.dumps(record, sort_keys=True) for record in records)
    assert secret not in encoded
    assert "python_code" not in encoded
