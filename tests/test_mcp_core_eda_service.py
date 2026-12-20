from datetime import datetime, timezone
import json
from pathlib import Path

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
)
from bayes_demand_fcst.mcp_core.contracts import McpErrorCode, McpResultStatus
from bayes_demand_fcst.mcp_core.service import DirectInspectionService

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"
UTC = timezone.utc


def _service(tmp_path: Path) -> DirectInspectionService:
    project = tmp_path / "project"
    project.mkdir(parents=True)
    return DirectInspectionService(project_root=project)


def _persist_run(
    service: DirectInspectionService,
    *,
    with_response: bool = True,
    with_review: bool = True,
) -> tuple[str, str]:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage5-service")
    run_dir = save_evidence_record(
        service.reports_root,
        bundle,
        code_revision="stage5-service",
        run_id=run_id,
    )
    finding_id = bundle.findings[0].finding_id
    if with_response:
        save_agent_response(
            run_dir,
            AgentResponse(
                run_id=run_id,
                artifact_id="eda_panel_fixture",
                facts=(
                    AgentFact(
                        statement="The deterministic fixture schema is persisted.",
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
                stop_rationale="One registered follow-up is sufficient.",
            ),
        )
    if with_review:
        assert with_response
        save_human_review(
            run_dir,
            HumanReview(
                run_id=run_id,
                reviewer="fixture-reviewer",
                reviewed_at_utc=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
                decisions=(
                    HumanDecision(
                        proposal_id="proposal_gap_inspection",
                        disposition=HumanDisposition.APPROVE,
                        rationale="The proposal is bounded and evidence-linked.",
                    ),
                ),
            ),
        )
    return run_id, finding_id


def test_direct_service_returns_compact_evidence(tmp_path: Path) -> None:
    service = _service(tmp_path)
    run_id, finding_id = _persist_run(service)

    result = service.get_eda_evidence(run_id)
    summary = service.inspect_report(run_id)

    assert result.status is McpResultStatus.OK
    assert result.artifact_id == "eda_panel_fixture"
    assert result.value["run_id"] == run_id
    assert finding_id in result.value["finding_ids"]
    assert result.value["finding_count"] == 7
    assert "path" not in result.value["artifact"]
    assert "selected_files" not in result.value["sampling"]
    assert summary.status is McpResultStatus.OK
    assert "selected_files" not in summary.value["sampling"]
    assert str(PROJECT_ROOT) not in json.dumps(result.to_dict())
    assert str(PROJECT_ROOT) not in json.dumps(summary.to_dict())


def test_direct_service_returns_reviewed_and_pending_review_states(
    tmp_path: Path,
) -> None:
    reviewed_service = _service(tmp_path / "reviewed")
    reviewed_id, _ = _persist_run(reviewed_service)
    pending_service = _service(tmp_path / "pending")
    pending_id, _ = _persist_run(pending_service, with_review=False)

    reviewed = reviewed_service.get_eda_review(reviewed_id)
    pending = pending_service.get_eda_review(pending_id)

    assert reviewed.status is McpResultStatus.OK
    assert reviewed.value["review_status"] == "reviewed"
    assert reviewed.approval_required is False
    assert reviewed.value["model_interpretation"]["authority"] == "model"
    assert reviewed.value["human_review"]["authority"] == "human"
    assert pending.status is McpResultStatus.WARNING
    assert pending.value["review_status"] == "pending_human_review"
    assert pending.value["human_review"] is None
    assert pending.approval_required is True
    assert pending.unresolved_decisions


def test_direct_service_blocks_review_without_model_interpretation(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    run_id, _ = _persist_run(
        service, with_response=False, with_review=False
    )

    result = service.get_eda_review(run_id)

    assert result.status is McpResultStatus.BLOCKED
    assert result.value["review_status"] == "not_started"
    assert result.value["model_interpretation"] is None
    assert result.error is None
    assert result.unresolved_decisions


def test_direct_service_returns_stable_report_errors_for_eda_resources(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)

    missing = service.get_eda_evidence("eda_0123456789abcdef")
    malformed = service.get_eda_review("../eda_0123456789abcdef")

    assert missing.status is McpResultStatus.UNAVAILABLE
    assert missing.error is not None
    assert missing.error.code is McpErrorCode.RESOURCE_UNAVAILABLE
    assert malformed.status is McpResultStatus.ERROR
    assert malformed.error is not None
    assert malformed.error.code is McpErrorCode.INVALID_RESOURCE_ID


def test_direct_service_maps_oversized_evidence_to_stable_record_error(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    run_id, _ = _persist_run(service)
    evidence_path = service.reports_root / run_id / "evidence.json"
    payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    payload["findings"][0]["value"] = {"oversized": "x" * 70_000}
    evidence_path.write_text(json.dumps(payload), encoding="utf-8")

    result = service.get_eda_evidence(run_id)

    assert result.status is McpResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is McpErrorCode.INVALID_RESOURCE_RECORD
    assert "output limit" not in result.error.message
