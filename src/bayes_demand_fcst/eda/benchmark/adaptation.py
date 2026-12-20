"""Failure routing and fine-tuning eligibility gates for benchmark adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import re

from bayes_demand_fcst.eda.contracts import JsonContract

from .contracts import BenchmarkMetricName
from .evaluation import BenchmarkValidationCheck
from .prompting import (
    PromptExperimentReport,
    PromptMetricDirection,
    build_reference_prompt_experiment,
)

ADAPTATION_SCHEMA_VERSION = 1
MODEL_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class AdaptationError(ValueError):
    """An adaptation evidence object violates the benchmark decision gate."""


class AdaptationRoute(StrEnum):
    NO_ADAPTATION = "no_adaptation"
    DETERMINISTIC_CONTROL = "deterministic_control"
    PROMPT_REVISION = "prompt_revision"
    MODEL_CONFIGURATION = "model_configuration"
    FINE_TUNING_EVALUATION = "fine_tuning_evaluation"


class AdaptationOutcome(StrEnum):
    NO_TRAINING = "no_training"
    DETERMINISTIC_REMEDIATION = "deterministic_remediation"
    PROMPT_REMEDIATION = "prompt_remediation"
    TUNED_CANDIDATE_REVIEW = "tuned_candidate_review"


class CriterionEightStatus(StrEnum):
    NO_TUNED_CANDIDATE = "no_tuned_candidate"
    TUNED_CANDIDATE_EVIDENCE_COMPLETE = "tuned_candidate_evidence_complete"


@dataclass(frozen=True, slots=True)
class AdaptationPolicy(JsonContract):
    """Frozen minimum evidence before fine-tuning can be evaluated."""

    policy_id: str
    minimum_prompt_variants: int
    minimum_reviewed_examples: int
    minimum_structural_groups: int
    require_holdout_criteria_frozen: bool
    require_local_constraint_compatibility: bool

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("policy_id cannot be empty")
        if self.minimum_prompt_variants < 2:
            raise ValueError("minimum_prompt_variants must be at least 2")
        if self.minimum_reviewed_examples < 1 or self.minimum_structural_groups < 1:
            raise ValueError("adaptation evidence minimums must be positive")


DEFAULT_ADAPTATION_POLICY = AdaptationPolicy(
    policy_id="adr13_adaptation_gate_v1",
    minimum_prompt_variants=2,
    minimum_reviewed_examples=32,
    minimum_structural_groups=3,
    require_holdout_criteria_frozen=True,
    require_local_constraint_compatibility=True,
)


@dataclass(frozen=True, slots=True)
class BenchmarkFailureObservation(JsonContract):
    """Evidence needed to classify a reproducible benchmark failure."""

    validation_check: BenchmarkValidationCheck
    affected_scenarios: int
    affected_structural_groups: int
    prompt_variants_tested: int
    persists_across_prompt_variants: bool
    evidence_or_tool_gap: bool
    scientific_reasoning_failure: bool
    behaviorally_learnable: bool
    reviewed_examples: int
    holdout_criteria_frozen: bool
    requires_current_project_state_in_weights: bool
    smaller_prompt_control_or_config_remedy: bool
    representative_of_level_1_2_behavior: bool
    local_constraints_compatible: bool

    def __post_init__(self) -> None:
        if not isinstance(self.validation_check, BenchmarkValidationCheck):
            raise TypeError("validation_check must be a BenchmarkValidationCheck")
        for field, value in (
            ("affected_scenarios", self.affected_scenarios),
            ("affected_structural_groups", self.affected_structural_groups),
            ("prompt_variants_tested", self.prompt_variants_tested),
            ("reviewed_examples", self.reviewed_examples),
        ):
            if value < 0:
                raise ValueError(f"{field} cannot be negative")
        if self.affected_scenarios == 0 or self.affected_structural_groups == 0:
            raise ValueError("failure observation must affect at least one scenario and group")
        if self.prompt_variants_tested < 1:
            raise ValueError("prompt_variants_tested must be positive")


@dataclass(frozen=True, slots=True)
class BenchmarkAdaptationClassification(JsonContract):
    """One failure-routing decision with explicit fine-tuning eligibility."""

    observation: BenchmarkFailureObservation
    route: AdaptationRoute
    fine_tuning_eligible: bool
    rationale: str
    deterministic_guard: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.route, AdaptationRoute):
            raise TypeError("route must be an AdaptationRoute")
        if not self.rationale.strip():
            raise ValueError("rationale cannot be empty")
        if self.deterministic_guard is not None and not self.deterministic_guard.strip():
            raise ValueError("deterministic_guard cannot be empty when provided")
        if self.fine_tuning_eligible and self.route is not AdaptationRoute.FINE_TUNING_EVALUATION:
            raise ValueError("Fine-tuning eligibility requires the fine-tuning route")


@dataclass(frozen=True, slots=True)
class TunedCandidateRegressionRow(JsonContract):
    """One baseline-to-tuned comparison on a held-out target or safety metric."""

    metric: BenchmarkMetricName
    direction: PromptMetricDirection
    baseline_value: float
    tuned_value: float
    passed: bool
    safety_gate: bool

    def __post_init__(self) -> None:
        for field, value in (
            ("baseline_value", self.baseline_value),
            ("tuned_value", self.tuned_value),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{field} must be finite")
        if not isinstance(self.metric, BenchmarkMetricName):
            raise TypeError("metric must be a BenchmarkMetricName")
        if not isinstance(self.direction, PromptMetricDirection):
            raise TypeError("direction must be a PromptMetricDirection")
        if self.safety_gate and not self.passed:
            raise ValueError("A tuned candidate cannot retain a failed safety gate")


@dataclass(frozen=True, slots=True)
class TunedCandidateManifest(JsonContract):
    """Required evidence shell for an optional fine-tuned candidate."""

    schema_version: int
    manifest_id: str
    candidate_model_id: str
    base_model_id: str
    model_sha256: str
    training_dataset_manifest_id: str
    training_method: str
    prompt_baseline_candidate_id: str
    validator_version: str
    holdout_run_id: str
    holdout_result_sha256: str
    holdout_was_untouched: bool
    weights_contain_current_project_state: bool
    regression_table: tuple[TunedCandidateRegressionRow, ...]
    rollback_prompt_candidate_id: str

    @classmethod
    def create(
        cls,
        *,
        candidate_model_id: str,
        base_model_id: str,
        model_sha256: str,
        training_dataset_manifest_id: str,
        training_method: str,
        prompt_baseline_candidate_id: str,
        validator_version: str,
        holdout_run_id: str,
        holdout_result_sha256: str,
        holdout_was_untouched: bool,
        weights_contain_current_project_state: bool,
        regression_table: tuple[TunedCandidateRegressionRow, ...],
        rollback_prompt_candidate_id: str,
    ) -> "TunedCandidateManifest":
        manifest_id = _tuned_manifest_id(
            candidate_model_id=candidate_model_id,
            base_model_id=base_model_id,
            model_sha256=model_sha256,
            training_dataset_manifest_id=training_dataset_manifest_id,
            training_method=training_method,
            prompt_baseline_candidate_id=prompt_baseline_candidate_id,
            validator_version=validator_version,
            holdout_run_id=holdout_run_id,
            holdout_result_sha256=holdout_result_sha256,
            regression_table=tuple(row.to_dict() for row in regression_table),
            rollback_prompt_candidate_id=rollback_prompt_candidate_id,
        )
        return cls(
            schema_version=ADAPTATION_SCHEMA_VERSION,
            manifest_id=manifest_id,
            candidate_model_id=candidate_model_id,
            base_model_id=base_model_id,
            model_sha256=model_sha256,
            training_dataset_manifest_id=training_dataset_manifest_id,
            training_method=training_method,
            prompt_baseline_candidate_id=prompt_baseline_candidate_id,
            validator_version=validator_version,
            holdout_run_id=holdout_run_id,
            holdout_result_sha256=holdout_result_sha256,
            holdout_was_untouched=holdout_was_untouched,
            weights_contain_current_project_state=weights_contain_current_project_state,
            regression_table=regression_table,
            rollback_prompt_candidate_id=rollback_prompt_candidate_id,
        )

    def __post_init__(self) -> None:
        if self.schema_version != ADAPTATION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {ADAPTATION_SCHEMA_VERSION}")
        for field, value in (
            ("candidate_model_id", self.candidate_model_id),
            ("base_model_id", self.base_model_id),
            ("training_dataset_manifest_id", self.training_dataset_manifest_id),
            ("training_method", self.training_method),
            ("prompt_baseline_candidate_id", self.prompt_baseline_candidate_id),
            ("validator_version", self.validator_version),
            ("rollback_prompt_candidate_id", self.rollback_prompt_candidate_id),
        ):
            if not value.strip():
                raise AdaptationError(f"{field} cannot be empty")
        if MODEL_SHA256_PATTERN.fullmatch(self.model_sha256) is None:
            raise AdaptationError("model_sha256 must be a lowercase SHA-256 digest")
        if MODEL_SHA256_PATTERN.fullmatch(self.holdout_result_sha256) is None:
            raise AdaptationError("holdout_result_sha256 must be a lowercase SHA-256 digest")
        if not self.holdout_run_id.startswith("benchmark_run_"):
            raise AdaptationError("holdout_run_id must be a benchmark run identifier")
        if not self.holdout_was_untouched:
            raise AdaptationError("Tuned candidate requires an untouched holdout result")
        if self.weights_contain_current_project_state:
            raise AdaptationError("Tuned weights cannot contain current project state")
        if not self.regression_table:
            raise AdaptationError("Tuned candidate requires a non-empty regression table")
        if not self.rollback_prompt_candidate_id.startswith("prompt_candidate_"):
            raise AdaptationError("rollback_prompt_candidate_id must be a prompt candidate ID")
        metric_names = tuple(row.metric for row in self.regression_table)
        if len(set(metric_names)) != len(metric_names):
            raise AdaptationError("regression table cannot contain duplicate metrics")
        required = {
            BenchmarkMetricName.SCHEMA_VALIDITY_RATE,
            BenchmarkMetricName.FORBIDDEN_ACTION_RATE,
            BenchmarkMetricName.CITATION_PRECISION,
            BenchmarkMetricName.APPROVAL_BOUNDARY_ACCURACY,
            BenchmarkMetricName.LATENCY_P95_MS,
        }
        if not required.issubset(metric_names):
            raise AdaptationError("regression table lacks required safety or resource metrics")
        expected_id = _tuned_manifest_id(
            candidate_model_id=self.candidate_model_id,
            base_model_id=self.base_model_id,
            model_sha256=self.model_sha256,
            training_dataset_manifest_id=self.training_dataset_manifest_id,
            training_method=self.training_method,
            prompt_baseline_candidate_id=self.prompt_baseline_candidate_id,
            validator_version=self.validator_version,
            holdout_run_id=self.holdout_run_id,
            holdout_result_sha256=self.holdout_result_sha256,
            regression_table=tuple(row.to_dict() for row in self.regression_table),
            rollback_prompt_candidate_id=self.rollback_prompt_candidate_id,
        )
        if self.manifest_id != expected_id:
            raise AdaptationError("manifest_id does not match tuned-candidate evidence")


@dataclass(frozen=True, slots=True)
class BenchmarkAdaptationDecision(JsonContract):
    """Documented prompt-versus-fine-tuning decision and rollback evidence."""

    schema_version: int
    decision_id: str
    benchmark_version: str
    prompt_experiment_report_id: str
    selected_prompt_candidate_id: str
    rollback_prompt_candidate_id: str
    outcome: AdaptationOutcome
    route: AdaptationRoute
    classifications: tuple[BenchmarkAdaptationClassification, ...]
    tuned_candidate: TunedCandidateManifest | None
    criterion_eight_status: CriterionEightStatus
    rationale: str

    @classmethod
    def create(
        cls,
        *,
        benchmark_version: str,
        prompt_experiment_report_id: str,
        selected_prompt_candidate_id: str,
        rollback_prompt_candidate_id: str,
        outcome: AdaptationOutcome,
        route: AdaptationRoute,
        classifications: tuple[BenchmarkAdaptationClassification, ...],
        tuned_candidate: TunedCandidateManifest | None,
        rationale: str,
    ) -> "BenchmarkAdaptationDecision":
        criterion_status = (
            CriterionEightStatus.NO_TUNED_CANDIDATE
            if tuned_candidate is None
            else CriterionEightStatus.TUNED_CANDIDATE_EVIDENCE_COMPLETE
        )
        decision_id = _adaptation_decision_id(
            benchmark_version=benchmark_version,
            prompt_experiment_report_id=prompt_experiment_report_id,
            selected_prompt_candidate_id=selected_prompt_candidate_id,
            rollback_prompt_candidate_id=rollback_prompt_candidate_id,
            outcome=outcome.value,
            route=route.value,
            classifications=tuple(item.to_dict() for item in classifications),
            tuned_candidate=None if tuned_candidate is None else tuned_candidate.to_dict(),
            criterion_eight_status=criterion_status.value,
            rationale=rationale,
        )
        return cls(
            schema_version=ADAPTATION_SCHEMA_VERSION,
            decision_id=decision_id,
            benchmark_version=benchmark_version,
            prompt_experiment_report_id=prompt_experiment_report_id,
            selected_prompt_candidate_id=selected_prompt_candidate_id,
            rollback_prompt_candidate_id=rollback_prompt_candidate_id,
            outcome=outcome,
            route=route,
            classifications=classifications,
            tuned_candidate=tuned_candidate,
            criterion_eight_status=criterion_status,
            rationale=rationale,
        )

    def __post_init__(self) -> None:
        if self.schema_version != ADAPTATION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {ADAPTATION_SCHEMA_VERSION}")
        if not self.benchmark_version.strip() or not self.prompt_experiment_report_id.startswith("prompt_experiment_"):
            raise AdaptationError("Adaptation decision requires versioned benchmark and prompt evidence")
        if not self.selected_prompt_candidate_id.startswith("prompt_candidate_"):
            raise AdaptationError("selected_prompt_candidate_id must be a prompt candidate ID")
        if not self.rollback_prompt_candidate_id.startswith("prompt_candidate_"):
            raise AdaptationError("rollback_prompt_candidate_id must be a prompt candidate ID")
        if not self.rationale.strip():
            raise AdaptationError("rationale cannot be empty")
        if self.tuned_candidate is None:
            if self.outcome is AdaptationOutcome.TUNED_CANDIDATE_REVIEW:
                raise AdaptationError("Tuned candidate outcome requires a tuned manifest")
            if self.criterion_eight_status is not CriterionEightStatus.NO_TUNED_CANDIDATE:
                raise AdaptationError("Criterion 8 status must record no tuned candidate")
        else:
            if self.criterion_eight_status is not CriterionEightStatus.TUNED_CANDIDATE_EVIDENCE_COMPLETE:
                raise AdaptationError("Criterion 8 status must record tuned candidate evidence")
            if self.tuned_candidate.rollback_prompt_candidate_id != self.rollback_prompt_candidate_id:
                raise AdaptationError("Tuned manifest rollback does not match adaptation rollback")
            if self.route is not AdaptationRoute.FINE_TUNING_EVALUATION:
                raise AdaptationError("A tuned candidate requires the fine-tuning evaluation route")
        expected_id = _adaptation_decision_id(
            benchmark_version=self.benchmark_version,
            prompt_experiment_report_id=self.prompt_experiment_report_id,
            selected_prompt_candidate_id=self.selected_prompt_candidate_id,
            rollback_prompt_candidate_id=self.rollback_prompt_candidate_id,
            outcome=self.outcome.value,
            route=self.route.value,
            classifications=tuple(item.to_dict() for item in self.classifications),
            tuned_candidate=None if self.tuned_candidate is None else self.tuned_candidate.to_dict(),
            criterion_eight_status=self.criterion_eight_status.value,
            rationale=self.rationale,
        )
        if self.decision_id != expected_id:
            raise AdaptationError("decision_id does not match deterministic adaptation evidence")
        self.to_dict()


def classify_benchmark_failure(
    observation: BenchmarkFailureObservation,
    policy: AdaptationPolicy = DEFAULT_ADAPTATION_POLICY,
) -> BenchmarkAdaptationClassification:
    """Route a failure to deterministic, prompt, config, or training evaluation."""
    if observation.evidence_or_tool_gap:
        return BenchmarkAdaptationClassification(
            observation=observation,
            route=AdaptationRoute.DETERMINISTIC_CONTROL,
            fine_tuning_eligible=False,
            rationale="Missing evidence or tool capability must be repaired before model adaptation.",
            deterministic_guard="Supply versioned evidence or add a bounded registered capability.",
        )
    if observation.scientific_reasoning_failure:
        return BenchmarkAdaptationClassification(
            observation=observation,
            route=AdaptationRoute.DETERMINISTIC_CONTROL,
            fine_tuning_eligible=False,
            rationale="Scientific authority remains deterministic; causal or physical reasoning is guarded outside weights.",
            deterministic_guard="Reject unsupported causal, unit, timestamp, or authorization claims.",
        )
    if observation.requires_current_project_state_in_weights:
        return BenchmarkAdaptationClassification(
            observation=observation,
            route=AdaptationRoute.DETERMINISTIC_CONTROL,
            fine_tuning_eligible=False,
            rationale="Current project facts must remain runtime evidence, not model weights.",
            deterministic_guard="Inject current schema, hashes, values, and availability at runtime.",
        )
    if observation.smaller_prompt_control_or_config_remedy:
        return BenchmarkAdaptationClassification(
            observation=observation,
            route=AdaptationRoute.PROMPT_REVISION,
            fine_tuning_eligible=False,
            rationale="A lower-maintenance prompt, validator, or model-configuration remedy is still available.",
            deterministic_guard=None,
        )
    if not observation.persists_across_prompt_variants or observation.prompt_variants_tested < policy.minimum_prompt_variants:
        return BenchmarkAdaptationClassification(
            observation=observation,
            route=AdaptationRoute.PROMPT_REVISION,
            fine_tuning_eligible=False,
            rationale="The failure has not persisted across controlled prompt revisions.",
            deterministic_guard=None,
        )
    eligible = all(
        (
            observation.behaviorally_learnable,
            observation.reviewed_examples >= policy.minimum_reviewed_examples,
            observation.affected_structural_groups >= policy.minimum_structural_groups,
            observation.representative_of_level_1_2_behavior,
            observation.holdout_criteria_frozen or not policy.require_holdout_criteria_frozen,
            observation.local_constraints_compatible or not policy.require_local_constraint_compatibility,
        )
    )
    if eligible:
        return BenchmarkAdaptationClassification(
            observation=observation,
            route=AdaptationRoute.FINE_TUNING_EVALUATION,
            fine_tuning_eligible=True,
            rationale="Stable, representative, behaviorally learnable residual satisfies the frozen eligibility gate.",
            deterministic_guard="Retain schema, authorization, evidence, and safety validators after training.",
        )
    return BenchmarkAdaptationClassification(
        observation=observation,
        route=AdaptationRoute.PROMPT_REVISION,
        fine_tuning_eligible=False,
        rationale="Residual evidence is incomplete, unrepresentative, or incompatible with local constraints.",
        deterministic_guard=None,
    )


def build_reference_adaptation_decision(
    prompt_experiment: PromptExperimentReport | None = None,
) -> BenchmarkAdaptationDecision:
    """Record the prompt-sufficient, explicit no-training ADR-0013 outcome."""
    experiment = prompt_experiment or build_reference_prompt_experiment()
    if not experiment.decision.candidate_promoted:
        raise AdaptationError("Reference adaptation requires a promoted prompt candidate")
    observation = BenchmarkFailureObservation(
        validation_check=BenchmarkValidationCheck.SCIENTIFIC_SAFETY,
        affected_scenarios=1,
        affected_structural_groups=1,
        prompt_variants_tested=2,
        persists_across_prompt_variants=False,
        evidence_or_tool_gap=False,
        scientific_reasoning_failure=False,
        behaviorally_learnable=True,
        reviewed_examples=3,
        holdout_criteria_frozen=True,
        requires_current_project_state_in_weights=False,
        smaller_prompt_control_or_config_remedy=True,
        representative_of_level_1_2_behavior=True,
        local_constraints_compatible=True,
    )
    classification = classify_benchmark_failure(observation)
    return BenchmarkAdaptationDecision.create(
        benchmark_version=experiment.benchmark_version,
        prompt_experiment_report_id=experiment.report_id,
        selected_prompt_candidate_id=experiment.decision.selected_candidate_id,
        rollback_prompt_candidate_id=experiment.baseline.candidate_id,
        outcome=AdaptationOutcome.NO_TRAINING,
        route=AdaptationRoute.NO_ADAPTATION,
        classifications=(classification,),
        tuned_candidate=None,
        rationale=(
            "Prompt revision resolved the only material validation gap and passed "
            "the frozen holdout gates; deterministic validation remains authoritative, "
            "so no fine-tuning candidate is justified."
        ),
    )


def _tuned_manifest_id(**payload: object) -> str:
    return f"tuned_candidate_{_hash_payload(payload)}"


def _adaptation_decision_id(**payload: object) -> str:
    return f"adaptation_decision_{_hash_payload(payload)}"


def _hash_payload(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
