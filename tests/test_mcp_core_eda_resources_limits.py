import json
from pathlib import Path

import pytest

from bayes_demand_fcst.eda import (
    load_run_record,
    make_run_id,
    profile_parquet_artifact,
    save_evidence_record,
)
from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.eda_resources import (
    EdaResourceError,
    compact_evidence_record,
    compact_review_record,
)
from bayes_demand_fcst.mcp_core.service import DirectInspectionService

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _record(tmp_path: Path) -> tuple[dict[str, object], str]:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage5-limits")
    run_dir = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="stage5-limits",
        run_id=run_id,
    )
    return load_run_record(run_dir), run_id


def test_evidence_truncation_preserves_original_counts(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)
    evidence = record["evidence"]
    assert isinstance(evidence, dict)
    template = evidence["findings"][0]
    evidence["findings"] = [
        {
            **json.loads(json.dumps(template)),
            "finding_id": f"finding_{index:016x}",
        }
        for index in range(101)
    ]

    value, _, _, warnings = compact_evidence_record(record, expected_run_id=run_id)

    assert value["finding_count"] == 101
    assert len(value["finding_ids"]) == 100
    assert len(value["findings"]) == 100
    assert warnings == ("Only the first 100 findings were included; 1 were omitted.",)


def test_review_validates_references_beyond_serialized_limit(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)
    evidence = record["evidence"]
    assert isinstance(evidence, dict)
    finding_id = evidence["findings"][0]["finding_id"]
    facts = [
        {
            "statement": f"Bounded deterministic fact {index}.",
            "finding_ids": [finding_id],
        }
        for index in range(100)
    ]
    facts.append(
        {
            "statement": "An invalid omitted fact.",
            "finding_ids": ["finding_aaaaaaaaaaaaaaaa"],
        }
    )
    record["agent_response"] = {
        "run_id": run_id,
        "artifact_id": "eda_panel_fixture",
        "facts": facts,
        "hypotheses": [],
        "risks": [],
        "proposed_followups": [],
        "stop_rationale": "No follow-up is proposed.",
    }

    with pytest.raises(EdaResourceError, match="unknown finding"):
        compact_review_record(record, expected_run_id=run_id)


def test_service_rejects_oversized_persisted_eda_file(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    service = DirectInspectionService(project_root=project)
    _, run_id = _record(service.reports_root)
    evidence_path = service.reports_root / run_id / "evidence.json"
    evidence_path.write_text("x" * 1_100_000, encoding="utf-8")

    result = service.get_eda_evidence(run_id)

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is McpErrorCode.INVALID_RESOURCE_RECORD
    assert "file size limit" in result.error.message


def test_eda_service_reads_do_not_modify_persisted_records(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    service = DirectInspectionService(project_root=project)
    _, run_id = _record(service.reports_root)
    record_dir = service.reports_root / run_id
    before = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in record_dir.glob("*.json")
    }

    service.get_eda_evidence(run_id)
    service.get_eda_review(run_id)

    after = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in record_dir.glob("*.json")
    }
    assert after == before
