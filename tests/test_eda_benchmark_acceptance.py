from __future__ import annotations

import json
from pathlib import Path

import pytest

from bayes_demand_fcst.eda.benchmark import (
    AcceptanceState,
    AdaptationRoute,
    CriterionEightStatus,
    build_reference_acceptance_report,
)

PROJECT_ROOT = Path(__file__).parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "eda" / "adr13_acceptance_v1.json"


def test_adr_acceptance_report_verifies_all_eight_criteria() -> None:
    report = build_reference_acceptance_report(PROJECT_ROOT)

    assert report.status is AcceptanceState.ACCEPTED
    assert [item.number for item in report.criteria] == list(range(1, 9))
    assert all(item.passed for item in report.criteria)
    assert len(report.implementation_commits) == 7
    assert report == build_reference_acceptance_report(PROJECT_ROOT)
    assert all(Path(item.path).as_posix() == item.path for item in report.evidence_artifacts)


def test_acceptance_failure_routing_and_no_training_are_explicit() -> None:
    report = build_reference_acceptance_report(PROJECT_ROOT)
    criterion_6 = report.criteria[5]
    criterion_8 = report.criteria[7]

    assert AdaptationRoute.DETERMINISTIC_CONTROL.value in criterion_6.evidence_ids
    assert AdaptationRoute.PROMPT_REVISION.value in criterion_6.evidence_ids
    assert CriterionEightStatus.NO_TUNED_CANDIDATE.value in criterion_8.evidence_ids
    assert "no-training" in criterion_8.summary


def test_acceptance_report_rejects_stale_persisted_evidence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        build_reference_acceptance_report(tmp_path)


def test_reference_acceptance_report_is_persisted() -> None:
    if not REPORT_PATH.exists():
        pytest.skip("report is persisted after the Stage 8 acceptance run")
    report = build_reference_acceptance_report(PROJECT_ROOT)
    assert json.loads(REPORT_PATH.read_text(encoding="utf-8")) == report.to_dict()
