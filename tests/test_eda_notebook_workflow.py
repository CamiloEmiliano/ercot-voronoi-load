from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bayes_demand_fcst.eda import (
    HumanDecision,
    HumanDisposition,
    HumanReview,
    NotebookRunResult,
    make_run_id,
    profile_parquet_artifact,
    run_notebook_workflow,
)


PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"
UTC = timezone.utc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manual_handoff(run_id: str, finding_id: str) -> dict[str, object]:
    return {
        "run_id": run_id,
        "artifact_id": "eda_panel_fixture",
        "facts": [
            {
                "statement": "The sampled fixture has a regular timestamp axis.",
                "finding_ids": [finding_id],
            }
        ],
        "hypotheses": [],
        "risks": [],
        "proposed_followups": [
            {
                "proposal_id": "proposal_gap_inspection",
                "check_id": "inspect_timestamp_gaps",
                "parameters": {"max_gap_hours": 6},
                "rationale": "Inspect timestamp gaps with the registered bounded check.",
                "finding_ids": [finding_id],
            }
        ],
        "stop_rationale": "One evidence-linked follow-up is sufficient.",
    }


def test_notebook_workflow_completes_fixture_handoff_and_review(tmp_path: Path) -> None:
    before = _sha256(FIXTURE_PATH)
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage6-test")
    timestamp = next(finding for finding in bundle.findings if finding.kind.value == "timestamp")
    review = HumanReview(
        run_id=run_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 3, 12, 0, tzinfo=UTC),
        decisions=(
            HumanDecision(
                proposal_id="proposal_gap_inspection",
                disposition=HumanDisposition.APPROVE,
                rationale="Registered and evidence-linked.",
            ),
        ),
    )

    result = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="eda_panel_fixture",
        reports_root=tmp_path,
        code_revision="stage6-test",
        max_files=1,
        agent_payload=_manual_handoff(run_id, timestamp.finding_id),
        human_review=review,
    )

    assert isinstance(result, NotebookRunResult)
    assert result.run_id == run_id
    assert result.run_dir == tmp_path / run_id
    assert result.agent_response_saved is True
    assert result.human_review_saved is True
    assert result.figures
    assert _sha256(FIXTURE_PATH) == before
    assert (result.run_dir / "evidence.json").exists()
    assert (result.run_dir / "agent_response.json").exists()
    assert (result.run_dir / "human_review.json").exists()
    evidence = json.loads((result.run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert len(evidence["figures"]) == len(result.figures)
    assert all((result.run_dir / figure.path).exists() for figure in result.figures)


def test_notebook_workflow_writes_human_readable_handoff_files(tmp_path: Path) -> None:
    result = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="eda_panel_fixture",
        reports_root=tmp_path,
        code_revision="stage6-readable-ui",
        max_files=1,
    )

    summary = result.summary_path.read_text(encoding="utf-8")
    handoff = result.handoff_request_path.read_text(encoding="utf-8")

    assert result.summary_path.name == "summary.md"
    assert result.handoff_request_path.name == "handoff_request.md"
    assert "# Level 1 EDA Summary" in summary
    assert "48 rows" in summary
    assert "Timestamp quality" in summary
    assert '"allowed_checks"' not in summary
    assert "# EDA Agent Review Request" in handoff


def test_notebook_workflow_refreshes_derived_handoff_markdown(tmp_path: Path) -> None:
    result = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="eda_panel_fixture",
        reports_root=tmp_path,
        code_revision="stage6-readable-ui",
        max_files=1,
    )
    result.handoff_request_path.write_text("stale derived view", encoding="utf-8")

    repeated = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="eda_panel_fixture",
        reports_root=tmp_path,
        code_revision="stage6-readable-ui",
        max_files=1,
    )

    repeated_handoff = repeated.handoff_request_path.read_text(encoding="utf-8")
    assert repeated_handoff != "stale derived view"
    assert "# EDA Agent Review Request" in repeated_handoff
    assert repeated.run_id in repeated_handoff
    assert "Save the response as `agent_payload.json`" in repeated_handoff


def test_notebook_workflow_accepts_agent_response_file_and_simple_decisions(
    tmp_path: Path,
) -> None:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage6-file-handoff")
    timestamp = next(finding for finding in bundle.findings if finding.kind.value == "timestamp")
    run_dir = tmp_path / run_id
    run_dir.mkdir(parents=True)
    response_path = run_dir / "agent_payload.json"
    response_path.write_text(
        json.dumps(_manual_handoff(run_id, timestamp.finding_id)),
        encoding="utf-8",
    )

    result = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="eda_panel_fixture",
        reports_root=tmp_path,
        code_revision="stage6-file-handoff",
        max_files=1,
        agent_payload_path=response_path,
        human_decisions={
            "proposal_gap_inspection": {
                "disposition": "approve",
                "rationale": "The registered check is bounded and evidence-linked.",
            }
        },
        reviewer="notebook-user",
    )

    assert result.agent_response_saved is True
    assert result.human_review_saved is True
    assert result.agent_review_path is not None
    assert "# Agent Review" in result.agent_review_path.read_text(encoding="utf-8")
    assert (run_dir / "agent_response.json").exists()
    assert (run_dir / "human_review.json").exists()

    repeated = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="eda_panel_fixture",
        reports_root=tmp_path,
        code_revision="stage6-file-handoff",
        max_files=1,
        agent_payload_path=response_path,
        human_decisions={
            "proposal_gap_inspection": {
                "disposition": "approve",
                "rationale": "The registered check is bounded and evidence-linked.",
            }
        },
        reviewer="notebook-user",
    )
    assert repeated.human_review_saved is True
    assert repeated.run_id == result.run_id


def test_notebook_workflow_supports_real_panel_without_model_or_review(tmp_path: Path) -> None:
    result = run_notebook_workflow(
        project_root=PROJECT_ROOT,
        artifact_id="ercot_hourly_panel",
        reports_root=tmp_path,
        code_revision="stage6-real-panel",
        max_files=1,
    )

    assert result.bundle.artifact.row_count == 105192
    assert result.bundle.sampling.selected_rows < result.bundle.sampling.available_rows
    assert result.bundle.sampling.selected_rows > 0
    assert result.agent_response_saved is False
    assert result.human_review_saved is False
    assert len(result.figures) >= 1
    assert (result.run_dir / "evidence.json").exists()
    assert (result.run_dir / "agent_response.json").exists() is False


def test_notebook_uses_package_workflow_without_embedded_profiler() -> None:
    notebook_path = PROJECT_ROOT / "notebooks" / "01_agentic_eda.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code = "\n\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )

    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            compile("".join(cell.get("source", [])), notebook_path.name, "exec")
    assert "run_notebook_workflow" in code
    assert "def profile_panel" not in code
    assert "evidence_bundle =" not in code
    assert 'print(json.dumps(result.bundle' not in code
    assert 'print(json.dumps(handoff_context' not in code
    assert "AGENT_RESPONSE_FILE" in code
    assert "HUMAN_DECISIONS" in code
    assert notebook.get("nbformat") == 4


def test_notebook_workflow_rejects_unapproved_human_review_without_agent(tmp_path: Path) -> None:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    run_id = make_run_id(bundle, code_revision="stage6-test")
    review = HumanReview(
        run_id=run_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 3, 12, 0, tzinfo=UTC),
        decisions=(),
    )

    with pytest.raises(ValueError, match="agent response"):
        run_notebook_workflow(
            project_root=PROJECT_ROOT,
            artifact_id="eda_panel_fixture",
            reports_root=tmp_path,
            code_revision="stage6-test",
            max_files=1,
            human_review=review,
        )
