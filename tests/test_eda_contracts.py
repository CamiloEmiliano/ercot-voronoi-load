from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from bayes_demand_fcst.eda import (
    AgentFact,
    AgentResponse,
    ArtifactReference,
    Finding,
    FindingKind,
    HumanDecision,
    HumanDisposition,
    HumanReview,
    ProposedFollowUp,
    SamplingMetadata,
    make_finding_id,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "eda_panel.parquet"
UTC = timezone.utc


def _artifact() -> ArtifactReference:
    return ArtifactReference(
        artifact_id="artifact_eda_panel_fixture_v1",
        path="tests/fixtures/eda_panel.parquet",
        format="parquet",
        file_count=1,
        row_count=48,
        sha256="a" * 64,
    )


def _finding() -> Finding:
    return Finding.create(
        kind=FindingKind.TIMESTAMP,
        artifact_id=_artifact().artifact_id,
        analysis_id="timestamp_profile_v1",
        summary="The fixture has one UTC timestamp per hour.",
        value={"row_count": 48, "duplicate_count": 0},
    )


def test_eda_fixture_is_small_deterministic_and_utc() -> None:
    frame = pd.read_parquet(FIXTURE_PATH)
    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True)

    assert len(frame) == 48
    assert timestamps.nunique() == 48
    assert (timestamps.diff().dropna() == pd.Timedelta(hours=1)).all()
    assert str(timestamps.dt.tz) == "UTC"
    assert {"load_mw", "tmpf_regional", "weather_coverage", "source_file"} <= set(frame.columns)
    assert frame["tmpf_regional"].isna().any()
    assert frame["load_mw"].notna().all()


def test_artifact_and_sampling_contracts_validate_bounds() -> None:
    artifact = _artifact()
    sampling = SamplingMetadata(
        strategy="ordered_head",
        ordering="timestamp_utc ascending",
        seed=20261201,
        available_rows=48,
        selected_rows=24,
        selected_files=(artifact.path,),
        reason="Compact acceptance fixture",
    )

    assert artifact.to_dict()["sha256"] == "a" * 64
    assert sampling.to_dict()["selected_files"] == [artifact.path]
    with pytest.raises(ValueError, match="available_rows"):
        SamplingMetadata(
            strategy="ordered_head",
            ordering="timestamp_utc ascending",
            seed=20261201,
            available_rows=12,
            selected_rows=24,
            selected_files=(artifact.path,),
            reason="invalid sample",
        )


def test_finding_ids_are_stable_across_mapping_order() -> None:
    first = make_finding_id("artifact_x", "missingness_v1", {"load_mw": 0.0, "tmpf": 0.25})
    second = make_finding_id("artifact_x", "missingness_v1", {"tmpf": 0.25, "load_mw": 0.0})

    assert first == second
    assert first.startswith("finding_")
    finding = _finding()
    assert finding.finding_id == make_finding_id(
        finding.artifact_id,
        finding.analysis_id,
        finding.value,
    )


def test_agent_response_and_human_review_are_json_serializable() -> None:
    finding = _finding()
    response = AgentResponse(
        run_id="eda_run_20261201T120000Z",
        artifact_id=_artifact().artifact_id,
        facts=(AgentFact(statement="The timestamps are hourly.", finding_ids=(finding.finding_id,)),),
        hypotheses=(),
        risks=(),
        proposed_followups=(
            ProposedFollowUp(
                proposal_id="proposal_gap_inspection",
                check_id="inspect_timestamp_gaps",
                parameters={"max_gap_hours": 6},
                rationale="Confirm whether the clean gap count remains stable on a full artifact.",
                finding_ids=(finding.finding_id,),
            ),
        ),
        stop_rationale="The fixture contract is sufficient for Stage 1.",
    )
    review = HumanReview(
        run_id=response.run_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 1, 12, 5, tzinfo=UTC),
        decisions=(
            HumanDecision(
                proposal_id="proposal_gap_inspection",
                disposition=HumanDisposition.APPROVE,
                rationale="Run the registered bounded check.",
            ),
        ),
    )

    response_payload = response.to_dict()
    review_payload = review.to_dict()

    assert response_payload["facts"][0]["finding_ids"] == [finding.finding_id]
    assert response_payload["proposed_followups"][0]["parameters"] == {"max_gap_hours": 6}
    assert review_payload["decisions"][0]["disposition"] == "approve"
    assert review_payload["reviewed_at_utc"] == "2026-12-01T12:05:00+00:00"


def test_agent_response_rejects_unreferenced_facts() -> None:
    with pytest.raises(ValueError, match="finding_ids"):
        AgentFact(statement="Unsupported statement", finding_ids=())


def test_human_review_rejects_duplicate_proposal_decisions() -> None:
    decision = HumanDecision(
        proposal_id="proposal_gap_inspection",
        disposition=HumanDisposition.DEFER,
        rationale="Wait for the real-artifact run.",
    )

    with pytest.raises(ValueError, match="duplicate proposal decisions"):
        HumanReview(
            run_id="eda_run_20261201T120000Z",
            reviewer="fixture-reviewer",
            reviewed_at_utc=datetime(2026, 12, 1, 12, 5, tzinfo=UTC),
            decisions=(decision, decision),
        )
