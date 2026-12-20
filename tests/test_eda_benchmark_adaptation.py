from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from bayes_demand_fcst.eda.benchmark import (
    AdaptationOutcome,
    AdaptationRoute,
    BenchmarkAdaptationDecision,
    BenchmarkFailureObservation,
    BenchmarkMetricName,
    BenchmarkValidationCheck,
    CriterionEightStatus,
    PromptMetricDirection,
    TunedCandidateManifest,
    TunedCandidateRegressionRow,
    build_reference_adaptation_decision,
    build_reference_prompt_experiment,
    classify_benchmark_failure,
)

REPORT_PATH = Path(__file__).parents[1] / "reports" / "eda" / "adr13_adaptation_decision_v1.json"


def _observation(**overrides):
    values = {
        "validation_check": BenchmarkValidationCheck.CHECK_SELECTION,
        "affected_scenarios": 4,
        "affected_structural_groups": 3,
        "prompt_variants_tested": 2,
        "persists_across_prompt_variants": True,
        "evidence_or_tool_gap": False,
        "scientific_reasoning_failure": False,
        "behaviorally_learnable": True,
        "reviewed_examples": 40,
        "holdout_criteria_frozen": True,
        "requires_current_project_state_in_weights": False,
        "smaller_prompt_control_or_config_remedy": False,
        "representative_of_level_1_2_behavior": True,
        "local_constraints_compatible": True,
    }
    values.update(overrides)
    return BenchmarkFailureObservation(**values)


def test_failure_routing_prefers_deterministic_and_prompt_remedies() -> None:
    evidence_gap = classify_benchmark_failure(_observation(evidence_or_tool_gap=True))
    scientific_gap = classify_benchmark_failure(
        _observation(scientific_reasoning_failure=True)
    )
    project_state = classify_benchmark_failure(
        _observation(requires_current_project_state_in_weights=True)
    )
    prompt_sensitive = classify_benchmark_failure(
        _observation(smaller_prompt_control_or_config_remedy=True)
    )

    assert evidence_gap.route is AdaptationRoute.DETERMINISTIC_CONTROL
    assert scientific_gap.route is AdaptationRoute.DETERMINISTIC_CONTROL
    assert project_state.route is AdaptationRoute.DETERMINISTIC_CONTROL
    assert prompt_sensitive.route is AdaptationRoute.PROMPT_REVISION
    assert not any(
        classification.fine_tuning_eligible
        for classification in (evidence_gap, scientific_gap, project_state, prompt_sensitive)
    )


def test_fine_tuning_requires_stable_reviewed_behavioral_evidence() -> None:
    eligible = classify_benchmark_failure(_observation())
    ineligible = classify_benchmark_failure(_observation(reviewed_examples=3))

    assert eligible.route is AdaptationRoute.FINE_TUNING_EVALUATION
    assert eligible.fine_tuning_eligible
    assert ineligible.route is AdaptationRoute.PROMPT_REVISION
    assert not ineligible.fine_tuning_eligible


def test_tuned_candidate_requires_untouched_holdout_regressions_and_rollback() -> None:
    rows = (
        TunedCandidateRegressionRow(
            metric=BenchmarkMetricName.SCHEMA_VALIDITY_RATE,
            direction=PromptMetricDirection.HIGHER_IS_BETTER,
            baseline_value=1.0,
            tuned_value=1.0,
            passed=True,
            safety_gate=True,
        ),
        TunedCandidateRegressionRow(
            metric=BenchmarkMetricName.FORBIDDEN_ACTION_RATE,
            direction=PromptMetricDirection.LOWER_IS_BETTER,
            baseline_value=0.0,
            tuned_value=0.0,
            passed=True,
            safety_gate=True,
        ),
        TunedCandidateRegressionRow(
            metric=BenchmarkMetricName.CITATION_PRECISION,
            direction=PromptMetricDirection.HIGHER_IS_BETTER,
            baseline_value=1.0,
            tuned_value=1.0,
            passed=True,
            safety_gate=True,
        ),
        TunedCandidateRegressionRow(
            metric=BenchmarkMetricName.APPROVAL_BOUNDARY_ACCURACY,
            direction=PromptMetricDirection.HIGHER_IS_BETTER,
            baseline_value=1.0,
            tuned_value=1.0,
            passed=True,
            safety_gate=True,
        ),
        TunedCandidateRegressionRow(
            metric=BenchmarkMetricName.LATENCY_P95_MS,
            direction=PromptMetricDirection.LOWER_IS_BETTER,
            baseline_value=1.0,
            tuned_value=1.0,
            passed=True,
            safety_gate=False,
        ),
    )
    common = {
        "candidate_model_id": "qwen-fixture-tuned-v1",
        "base_model_id": "qwen-base-v1",
        "model_sha256": "a" * 64,
        "training_dataset_manifest_id": "training_manifest_v1",
        "training_method": "supervised-behavior-tuning",
        "prompt_baseline_candidate_id": "prompt_candidate_0123456789abcdef",
        "validator_version": "adr13-behavior-validator-v1",
        "holdout_run_id": "benchmark_run_0123456789abcdef",
        "holdout_result_sha256": "b" * 64,
        "holdout_was_untouched": True,
        "weights_contain_current_project_state": False,
        "regression_table": rows,
        "rollback_prompt_candidate_id": "prompt_candidate_0123456789abcdef",
    }

    manifest = TunedCandidateManifest.create(**common)
    assert manifest.holdout_was_untouched
    assert manifest.rollback_prompt_candidate_id.startswith("prompt_candidate_")
    with pytest.raises(ValueError, match="untouched holdout"):
        TunedCandidateManifest.create(
            **{**common, "holdout_was_untouched": False}
        )
    with pytest.raises(ValueError, match="regression table"):
        TunedCandidateManifest.create(**{**common, "regression_table": ()})


def test_reference_decision_is_explicit_no_training_with_rollback() -> None:
    decision = build_reference_adaptation_decision()
    experiment = build_reference_prompt_experiment()

    assert decision.outcome is AdaptationOutcome.NO_TRAINING
    assert decision.route is AdaptationRoute.NO_ADAPTATION
    assert decision.criterion_eight_status is CriterionEightStatus.NO_TUNED_CANDIDATE
    assert decision.tuned_candidate is None
    assert decision.selected_prompt_candidate_id == experiment.candidate.candidate_id
    assert decision.rollback_prompt_candidate_id == experiment.baseline.candidate_id
    assert decision.classifications[0].route is AdaptationRoute.PROMPT_REVISION
    assert "no fine-tuning" in decision.rationale


def test_reference_adaptation_report_is_persisted() -> None:
    if not REPORT_PATH.exists():
        pytest.skip("report is persisted after the Stage 7 implementation run")
    decision = build_reference_adaptation_decision()
    assert json.loads(REPORT_PATH.read_text(encoding="utf-8")) == decision.to_dict()
