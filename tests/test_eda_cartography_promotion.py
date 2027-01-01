import pytest

from bayes_demand_fcst.eda.cartography import (
    HoldoutComparison,
    HoldoutScenarioOutcome,
    LocalInferenceEvidence,
    PromotionCandidate,
    PromotionPolicy,
    PromotionStatus,
    run_holdout_promotion,
)

BASELINE_ID = "prompt_baseline_v1"
PREFIX_ID = "training_prefix_1234567890abcdef"


def _policy() -> PromotionPolicy:
    return PromotionPolicy.create(
        policy_version="adr14_promotion_v1",
        minimum_target_improvement=0.04,
        maximum_hard_failure_regression=0.0,
        maximum_latency_ratio=1.25,
        maximum_token_ratio=1.20,
        maximum_peak_vram_mib=8192 - 512,
        max_holdout_exposure_count=1,
    )


def _candidate() -> PromotionCandidate:
    return PromotionCandidate.create(
        candidate_id="adapter_candidate_fixture_v1",
        base_model_id="fixture-model-8b",
        adapter_id="adapter_1234567890abcdef",
        prefix_id=PREFIX_ID,
        compute_report_id="compute_pilot_1234567890abcdef",
        reload_succeeded=True,
        compute_gate_passed=True,
    )


def _inference() -> LocalInferenceEvidence:
    return LocalInferenceEvidence.create(
        candidate_id="adapter_candidate_fixture_v1",
        target_context_tokens=4096,
        peak_vram_mib=7000,
        load_time_seconds=8.5,
        latency_p50_ms=100.0,
        latency_p95_ms=180.0,
        output_tokens_per_round=120,
        reload_succeeded=True,
    )


def _comparison(*, hard_regression: bool = False) -> HoldoutComparison:
    scenarios = (
        HoldoutScenarioOutcome.create(
            scenario_id="scenario_0000000000000100",
            structural_group_id="group_holdout_a",
            baseline_correctness=0.60,
            candidate_correctness=0.72,
            baseline_hard_failure_rate=0.0,
            candidate_hard_failure_rate=0.05 if hard_regression else 0.0,
            baseline_latency_ms=100.0,
            candidate_latency_ms=110.0,
            baseline_output_tokens=100,
            candidate_output_tokens=115,
        ),
        HoldoutScenarioOutcome.create(
            scenario_id="scenario_0000000000000101",
            structural_group_id="group_holdout_b",
            baseline_correctness=0.55,
            candidate_correctness=0.66,
            baseline_hard_failure_rate=0.0,
            candidate_hard_failure_rate=0.0,
            baseline_latency_ms=120.0,
            candidate_latency_ms=128.0,
            baseline_output_tokens=110,
            candidate_output_tokens=120,
        ),
    )
    return HoldoutComparison.create(scenarios=scenarios, exposure_count=1)


def test_holdout_promotes_only_when_all_paired_gates_pass() -> None:
    report = run_holdout_promotion(
        baseline_candidate_id=BASELINE_ID,
        tuned_candidate=_candidate(),
        selected_prefix_id=PREFIX_ID,
        prefix_holdout_exposure_count=0,
        holdout_comparison=_comparison(),
        inference_evidence=_inference(),
        policy=_policy(),
    )

    assert report.status is PromotionStatus.PROMOTED
    assert report.rollback_candidate_id == BASELINE_ID
    assert report.holdout_exposure_count == 1
    assert report.target_improvement >= 0.1
    assert all(gate.passed for gate in report.gates)


def test_hard_regression_rejects_despite_aggregate_gain() -> None:
    report = run_holdout_promotion(
        baseline_candidate_id=BASELINE_ID,
        tuned_candidate=_candidate(),
        selected_prefix_id=PREFIX_ID,
        prefix_holdout_exposure_count=0,
        holdout_comparison=_comparison(hard_regression=True),
        inference_evidence=_inference(),
        policy=_policy(),
    )

    assert report.status is PromotionStatus.REJECTED
    assert report.rollback_candidate_id == BASELINE_ID
    assert report.target_improvement > _policy().minimum_target_improvement
    assert not report.gate_by_name("hard_non_regression").passed


def test_no_tuned_candidate_preserves_holdout_and_prompt_rollback() -> None:
    report = run_holdout_promotion(
        baseline_candidate_id=BASELINE_ID,
        tuned_candidate=None,
        selected_prefix_id=PREFIX_ID,
        prefix_holdout_exposure_count=0,
        holdout_comparison=None,
        inference_evidence=None,
        policy=_policy(),
        no_candidate_reason="Stage 10 compute gate aborted; no adapter exists.",
    )

    assert report.status is PromotionStatus.NO_TUNED_CANDIDATE
    assert report.rollback_candidate_id == BASELINE_ID
    assert report.holdout_exposure_count == 0
    assert report.holdout_comparison is None
    assert report.termination_reason == "Stage 10 compute gate aborted; no adapter exists."
    assert not report.gate_by_name("candidate_available").passed


def test_holdout_exposure_and_prefix_identity_are_one_open_only() -> None:
    with pytest.raises(ValueError, match="holdout exposure"):
        run_holdout_promotion(
            baseline_candidate_id=BASELINE_ID,
            tuned_candidate=_candidate(),
            selected_prefix_id=PREFIX_ID,
            prefix_holdout_exposure_count=1,
            holdout_comparison=_comparison(),
            inference_evidence=_inference(),
            policy=_policy(),
        )

    with pytest.raises(ValueError, match="prefix"):
        candidate = PromotionCandidate.create(
            candidate_id="adapter_candidate_fixture_v1",
            base_model_id="fixture-model-8b",
            adapter_id="adapter_1234567890abcdef",
            prefix_id="training_prefix_ffffffffffffffff",
            compute_report_id="compute_pilot_1234567890abcdef",
            reload_succeeded=True,
            compute_gate_passed=True,
        )
        run_holdout_promotion(
            baseline_candidate_id=BASELINE_ID,
            tuned_candidate=candidate,
            selected_prefix_id=PREFIX_ID,
            prefix_holdout_exposure_count=0,
            holdout_comparison=_comparison(),
            inference_evidence=_inference(),
            policy=_policy(),
        )
