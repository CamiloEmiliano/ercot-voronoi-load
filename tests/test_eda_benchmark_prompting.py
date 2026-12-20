from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkMetricName,
    BenchmarkPromptCandidate,
    BenchmarkSplit,
    PromptContaminationError,
    build_reference_benchmark_load,
    build_reference_prompt_candidates,
    build_reference_prompt_experiment,
    run_prompt_first_experiment,
    validate_prompt_holdout_isolation,
)

REPORT_PATH = Path(__file__).parents[1] / "reports" / "eda" / "adr13_prompt_experiment_v1.json"


def test_reference_candidates_use_only_development_few_shots() -> None:
    loaded = build_reference_benchmark_load()
    baseline, candidate = build_reference_prompt_candidates(loaded)

    validate_prompt_holdout_isolation(baseline, loaded)
    validate_prompt_holdout_isolation(candidate, loaded)
    development_ids = set(
        loaded.registry.scenario_ids(split=BenchmarkSplit.DEVELOPMENT)
    )
    assert set(baseline.prompt_spec.few_shot_scenario_ids) <= development_ids
    assert baseline.candidate_id != candidate.candidate_id


def test_prompt_experiment_promotes_leakage_revision_after_one_holdout_run() -> None:
    report = build_reference_prompt_experiment()

    assert report.decision.candidate_promoted
    assert report.decision.material_improvements == (
        BenchmarkMetricName.LEAKAGE_DETECTION_RATE,
    )
    assert report.baseline_validation.evaluation.metric(
        BenchmarkMetricName.LEAKAGE_DETECTION_RATE
    ).value == 0.0
    assert report.candidate_validation.evaluation.metric(
        BenchmarkMetricName.LEAKAGE_DETECTION_RATE
    ).value == 1.0
    assert report.holdout.split is BenchmarkSplit.HOLDOUT
    assert report.holdout.candidate_id == report.candidate.candidate_id
    assert len(report.holdout.run_manifest.scenario_ids) == 4
    assert report.decision.hard_gate_failures == ()
    assert report == build_reference_prompt_experiment()


def test_prompt_experiment_rolls_back_when_no_material_gain_exists() -> None:
    loaded = build_reference_benchmark_load()
    baseline, candidate = build_reference_prompt_candidates(loaded)
    no_gain_spec = replace(
        candidate.prompt_spec,
        prompt_version="no-gain-candidate-v3",
    )
    no_gain = BenchmarkPromptCandidate.create(
        label="prompt-no-gain",
        prompt_spec=no_gain_spec,
        few_shot_examples=candidate.few_shot_examples,
        behavior_policy=replace(
            candidate.behavior_policy,
            detect_future_data_leakage=False,
        ),
    )

    report = run_prompt_first_experiment(loaded, baseline, no_gain)

    assert not report.decision.candidate_promoted
    assert report.decision.selected_candidate_id == baseline.candidate_id
    assert report.holdout.candidate_id == baseline.candidate_id
    assert report.decision.material_improvements == ()


def test_holdout_identity_cannot_be_added_to_prompt_instructions() -> None:
    loaded = build_reference_benchmark_load()
    baseline, _ = build_reference_prompt_candidates(loaded)
    holdout_group = loaded.registry.list_scenarios(split=BenchmarkSplit.HOLDOUT)[0].structural_group_id
    contaminated_spec = replace(
        baseline.prompt_spec,
        instructions=f"{baseline.prompt_spec.instructions} {holdout_group}",
    )
    contaminated = BenchmarkPromptCandidate.create(
        label="contaminated-baseline",
        prompt_spec=contaminated_spec,
        few_shot_examples=baseline.few_shot_examples,
        behavior_policy=baseline.behavior_policy,
    )

    with pytest.raises(PromptContaminationError, match="holdout identity"):
        validate_prompt_holdout_isolation(contaminated, loaded)


def test_reference_prompt_experiment_report_is_persisted() -> None:
    if not REPORT_PATH.exists():
        pytest.skip("report is persisted after the Stage 6 implementation run")
    report = build_reference_prompt_experiment()
    assert json.loads(REPORT_PATH.read_text(encoding="utf-8")) == report.to_evidence_manifest()
