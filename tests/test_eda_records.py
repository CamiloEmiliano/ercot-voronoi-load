from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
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
    register_figure,
    save_agent_response,
    save_evidence_record,
    save_human_review,
)


FIXTURE_PATH = Path(__file__).parents[1] / "tests" / "fixtures" / "eda_panel.parquet"
UTC = timezone.utc


def _bundle():
    return profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")


def _agent_response(run_id: str, finding_id: str) -> AgentResponse:
    return AgentResponse(
        run_id=run_id,
        artifact_id="eda_panel_fixture",
        facts=(
            AgentFact(
                statement="The fixture has a stable hourly timestamp axis.",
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
                rationale="Inspect gap intervals on the bounded artifact.",
                finding_ids=(finding_id,),
            ),
        ),
        stop_rationale="One registered follow-up is sufficient for this fixture.",
    )


def test_run_id_is_stable_and_changes_with_evidence(tmp_path: Path) -> None:
    bundle = _bundle()
    first = make_run_id(bundle, code_revision="abc1234")
    second = make_run_id(bundle, code_revision="abc1234")
    changed = make_run_id(bundle, code_revision="def5678")

    moved = replace(
        bundle,
        artifact=replace(bundle.artifact, path="/different/workspace/eda_panel.parquet"),
        sampling=replace(
            bundle.sampling,
            selected_files=("/different/workspace/eda_panel.parquet",),
        ),
    )

    assert first == second
    assert first == make_run_id(moved, code_revision="abc1234")
    assert first.startswith("eda_")
    assert changed != first


def test_evidence_record_is_restart_safe_and_complete(tmp_path: Path) -> None:
    bundle = _bundle()
    run_id = make_run_id(bundle, code_revision="abc1234")

    first = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )
    second = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )

    assert first == second == tmp_path / run_id
    assert (first / "evidence.json").exists()
    assert (first / "agent_response.json").exists() is False
    assert (first / "human_review.json").exists() is False
    assert (first / "figures").is_dir()
    payload = json.loads((first / "evidence.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == run_id
    assert payload["artifact"]["artifact_id"] == "eda_panel_fixture"
    assert payload["sampling"]["selected_rows"] == 48
    assert len(payload["findings"]) == 7
    assert {check["check_id"] for check in payload["allowed_checks"]} == {
        "inspect_timestamp_gaps",
        "summarize_load_by_hour",
        "summarize_temperature_bands",
    }
    assert payload["executed_checks"] == []
    assert payload["figures"] == []


def test_agent_response_and_human_review_persist_with_run_validation(tmp_path: Path) -> None:
    bundle = _bundle()
    run_id = make_run_id(bundle, code_revision="abc1234")
    run_dir = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )
    timestamp_finding = next(f for f in bundle.findings if f.kind.value == "timestamp")
    response = _agent_response(run_id, timestamp_finding.finding_id)
    review = HumanReview(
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
    )

    save_agent_response(run_dir, response)
    save_human_review(run_dir, review)

    record = load_run_record(run_dir)
    assert record["agent_response"]["facts"][0]["finding_ids"] == [timestamp_finding.finding_id]
    assert record["human_review"]["decisions"][0]["disposition"] == "approve"

    save_agent_response(run_dir, response)
    save_human_review(run_dir, review)


def test_record_rejects_conflicting_restarts_and_unrelated_run_ids(tmp_path: Path) -> None:
    bundle = _bundle()
    run_id = make_run_id(bundle, code_revision="abc1234")
    run_dir = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )
    timestamp_finding = next(f for f in bundle.findings if f.kind.value == "timestamp")
    response = _agent_response(run_id, timestamp_finding.finding_id)
    save_agent_response(run_dir, response)

    conflicting = AgentResponse(
        run_id=run_id,
        artifact_id=response.artifact_id,
        facts=response.facts,
        hypotheses=response.hypotheses,
        risks=response.risks,
        proposed_followups=response.proposed_followups,
        stop_rationale="Conflicting restart result.",
    )
    with pytest.raises(FileExistsError, match="different agent response"):
        save_agent_response(run_dir, conflicting)
    with pytest.raises(ValueError, match="run_id"):
        save_agent_response(run_dir, _agent_response("eda_other", timestamp_finding.finding_id))


def test_human_review_requires_known_agent_proposals(tmp_path: Path) -> None:
    bundle = _bundle()
    run_id = make_run_id(bundle, code_revision="abc1234")
    run_dir = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )
    timestamp_finding = next(f for f in bundle.findings if f.kind.value == "timestamp")
    save_agent_response(run_dir, _agent_response(run_id, timestamp_finding.finding_id))

    review = HumanReview(
        run_id=run_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
        decisions=(
            HumanDecision(
                proposal_id="proposal_not_in_response",
                disposition=HumanDisposition.DEFER,
                rationale="Unknown proposal.",
            ),
        ),
    )
    with pytest.raises(ValueError, match="proposal_id"):
        save_human_review(run_dir, review)

    incomplete = HumanReview(
        run_id=run_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
        decisions=(),
    )
    with pytest.raises(ValueError, match="missing proposal_id"):
        save_human_review(run_dir, incomplete)


def test_figure_registration_is_hashed_and_restart_safe(tmp_path: Path) -> None:
    bundle = _bundle()
    run_id = make_run_id(bundle, code_revision="abc1234")
    run_dir = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )
    figure = tmp_path / "hourly_load.csv"
    figure.write_text("hour,mean_load\n0,40000\n", encoding="utf-8")

    registered = register_figure(run_dir, figure, caption="Hourly load summary")
    repeated = register_figure(run_dir, figure, caption="Hourly load summary")
    restarted = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="abc1234",
        run_id=run_id,
        executed_checks=(),
    )

    assert restarted == run_dir
    assert registered == repeated
    assert (run_dir / registered.path).exists()
    evidence = json.loads((run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["figures"] == [registered.to_dict()]
    with pytest.raises(FileExistsError, match="different figure"):
        register_figure(run_dir, figure, caption="Conflicting caption")


def test_load_run_record_rejects_incomplete_and_corrupt_records(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="evidence.json"):
        load_run_record(tmp_path / "missing")

    run_dir = tmp_path / "broken"
    run_dir.mkdir()
    (run_dir / "evidence.json").write_text("not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_run_record(run_dir)
