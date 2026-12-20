from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from bayes_demand_fcst.eda import (
    AgentFact,
    AgentResponse,
    HumanDecision,
    HumanDisposition,
    HumanReview,
    ProposedFollowUp,
    load_run_record,
    make_run_id,
    profile_parquet_artifact,
    save_agent_response,
    save_evidence_record,
    save_human_review,
)
from bayes_demand_fcst.mcp_core.eda_resources import (
    EdaResourceError,
    compact_evidence_record,
    compact_review_record,
)

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"
UTC = timezone.utc


def _record(tmp_path: Path, *, reviewed: bool = True) -> tuple[dict[str, object], str]:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage5-test")
    run_dir = save_evidence_record(tmp_path, bundle, code_revision="stage5-test")
    finding_id = bundle.findings[0].finding_id
    response = AgentResponse(
        run_id=run_id,
        artifact_id="eda_panel_fixture",
        facts=(
            AgentFact(
                statement="The persisted fixture contains deterministic schema findings.",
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
                rationale="The registered check is bounded and evidence-linked.",
                finding_ids=(finding_id,),
            ),
        ),
        stop_rationale="One bounded follow-up is sufficient for this fixture.",
    )
    save_agent_response(run_dir, response)
    if reviewed:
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
                        rationale="The proposal is registered and evidence-linked.",
                    ),
                ),
            ),
        )
    return load_run_record(run_dir), run_id


def test_evidence_resource_preserves_ids_and_removes_local_paths(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)

    value, artifact_id, references, warnings = compact_evidence_record(
        record, expected_run_id=run_id
    )

    encoded = json.dumps(value, sort_keys=True)
    assert artifact_id == "eda_panel_fixture"
    assert value["run_id"] == run_id
    assert value["authority"] == "deterministic_eda_record"
    assert value["finding_count"] == 7
    assert len(value["finding_ids"]) == 7
    assert references[0]["finding_id"] == value["finding_ids"][0]
    assert value["artifact"]["artifact_id"] == artifact_id
    assert "path" not in value["artifact"]
    assert "selected_files" not in value["sampling"]
    assert value["sampling"]["selected_file_count"] == 1
    assert str(PROJECT_ROOT) not in encoded
    assert warnings == ()


def test_review_resource_separates_model_and_human_authority(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)

    value, artifact_id, warnings, unresolved, approval_required = compact_review_record(
        record, expected_run_id=run_id
    )

    assert artifact_id == "eda_panel_fixture"
    assert value["review_status"] == "reviewed"
    assert value["model_interpretation"]["authority"] == "model"
    assert value["human_review"]["authority"] == "human"
    assert value["human_review"]["record"]["decisions"][0]["proposal_id"] == (
        "proposal_gap_inspection"
    )
    assert warnings == ()
    assert unresolved == ()
    assert approval_required is False


def test_review_resource_marks_pending_human_decision(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path, reviewed=False)

    value, _, _, unresolved, approval_required = compact_review_record(
        record, expected_run_id=run_id
    )

    assert value["review_status"] == "pending_human_review"
    assert value["model_interpretation"]["authority"] == "model"
    assert value["human_review"] is None
    assert approval_required is True
    assert unresolved == ("Human review is not persisted for the proposed follow-ups.",)


def test_evidence_resource_rejects_duplicate_finding_ids(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)
    evidence = record["evidence"]
    assert isinstance(evidence, dict)
    evidence["findings"][0]["finding_id"] = evidence["findings"][1]["finding_id"]

    with pytest.raises(EdaResourceError, match="duplicate finding"):
        compact_evidence_record(record, expected_run_id=run_id)


def test_review_resource_rejects_mismatched_model_references(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)
    response = record["agent_response"]
    assert isinstance(response, dict)
    response["facts"][0]["finding_ids"] = ["finding_aaaaaaaaaaaaaaaa"]

    with pytest.raises(EdaResourceError, match="unknown finding"):
        compact_review_record(record, expected_run_id=run_id)


def test_evidence_resource_rejects_oversized_record(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)
    evidence = record["evidence"]
    assert isinstance(evidence, dict)
    evidence["findings"][0]["value"] = {"oversized": "x" * 70_000}

    with pytest.raises(EdaResourceError, match="output limit"):
        compact_evidence_record(record, expected_run_id=run_id)


def test_evidence_resource_rejects_non_finite_values(tmp_path: Path) -> None:
    record, run_id = _record(tmp_path)
    evidence = record["evidence"]
    assert isinstance(evidence, dict)
    evidence["findings"][0]["value"] = {"bad": float("nan")}

    with pytest.raises(EdaResourceError, match="JSON-safe"):
        compact_evidence_record(record, expected_run_id=run_id)
