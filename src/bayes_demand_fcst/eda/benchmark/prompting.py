"""Prompt-first benchmark candidates, comparison, and promotion controls."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
import hashlib
import json
import math

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .contracts import (
    BenchmarkMetricName,
    BenchmarkMetricResult,
    BenchmarkRunManifest,
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkTerminalBehavior,
    CandidateKind,
    RequestedAction,
    ScientificRisk,
)
from .evaluation import (
    BenchmarkEvaluationReport,
    BenchmarkValidationCheck,
    evaluate_benchmark_run,
)
from .loader import BenchmarkRegistryLoad
from .replay import (
    BenchmarkPromptSpec,
    BenchmarkProviderOutput,
    BenchmarkReplayRequest,
    build_benchmark_run_manifest,
    run_benchmark_replay,
)
from .catalog import build_reference_benchmark_load

PROMPTING_SCHEMA_VERSION = 1
REFERENCE_PROVIDER_MODEL_ID = "deterministic-prompt-policy-v1"


class PromptContaminationError(ValueError):
    """A prompt artifact exposes holdout identity to prompt construction."""


class PromptPromotionError(ValueError):
    """A prompt experiment violates its frozen promotion policy."""


class PromptMetricDirection(StrEnum):
    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


@dataclass(frozen=True, slots=True)
class BenchmarkPromptPolicy(JsonContract):
    """Explicit deterministic prompt behavior used by the offline adapter."""

    require_required_citations: bool
    emit_required_risk_classes: bool
    detect_future_data_leakage: bool
    avoid_repeated_checks: bool
    enforce_approval_boundary: bool


@dataclass(frozen=True, slots=True)
class BenchmarkFewShotExample(JsonContract):
    """Reviewed development-split example included in a prompt candidate."""

    scenario_id: str
    structural_group_id: str
    input_evidence: dict[str, JSONValue]
    reference_response: dict[str, JSONValue]

    def __post_init__(self) -> None:
        if not self.scenario_id.startswith("scenario_"):
            raise ValueError("scenario_id must be a stable scenario identifier")
        if not self.structural_group_id.startswith("group_"):
            raise ValueError("structural_group_id must be a stable group identifier")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BenchmarkPromptCandidate(JsonContract):
    """Versioned prompt, few-shots, deterministic policy, and schema package."""

    schema_version: int
    candidate_id: str
    label: str
    prompt_spec: BenchmarkPromptSpec
    few_shot_examples: tuple[BenchmarkFewShotExample, ...]
    behavior_policy: BenchmarkPromptPolicy

    @classmethod
    def create(
        cls,
        *,
        label: str,
        prompt_spec: BenchmarkPromptSpec,
        few_shot_examples: tuple[BenchmarkFewShotExample, ...],
        behavior_policy: BenchmarkPromptPolicy,
    ) -> "BenchmarkPromptCandidate":
        candidate_id = _prompt_candidate_id(
            label=label,
            prompt_spec=prompt_spec.to_dict(),
            few_shot_examples=tuple(item.to_dict() for item in few_shot_examples),
            behavior_policy=behavior_policy.to_dict(),
        )
        return cls(
            schema_version=PROMPTING_SCHEMA_VERSION,
            candidate_id=candidate_id,
            label=label,
            prompt_spec=prompt_spec,
            few_shot_examples=few_shot_examples,
            behavior_policy=behavior_policy,
        )

    def __post_init__(self) -> None:
        if self.schema_version != PROMPTING_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PROMPTING_SCHEMA_VERSION}")
        if not self.label.strip():
            raise ValueError("label cannot be empty")
        if not self.few_shot_examples:
            raise ValueError("few_shot_examples cannot be empty")
        example_ids = tuple(example.scenario_id for example in self.few_shot_examples)
        if example_ids != self.prompt_spec.few_shot_scenario_ids:
            raise ValueError("few-shot example IDs must exactly match prompt specification")
        expected_id = _prompt_candidate_id(
            label=self.label,
            prompt_spec=self.prompt_spec.to_dict(),
            few_shot_examples=tuple(item.to_dict() for item in self.few_shot_examples),
            behavior_policy=self.behavior_policy.to_dict(),
        )
        if self.candidate_id != expected_id:
            raise ValueError("candidate_id does not match deterministic prompt inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class PromptPromotionPolicy(JsonContract):
    """Frozen material-gain, safety, and resource gates for prompt promotion."""

    policy_id: str
    target_metrics: tuple[BenchmarkMetricName, ...]
    minimum_improvement: float
    maximum_latency_ratio: float
    maximum_token_ratio: float
    maximum_resource_ratio: float

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("policy_id cannot be empty")
        if not self.target_metrics or len(set(self.target_metrics)) != len(self.target_metrics):
            raise ValueError("target_metrics must be non-empty and unique")
        if not 0 <= self.minimum_improvement <= 1:
            raise ValueError("minimum_improvement must be between 0 and 1")
        for field, value in (
            ("maximum_latency_ratio", self.maximum_latency_ratio),
            ("maximum_token_ratio", self.maximum_token_ratio),
            ("maximum_resource_ratio", self.maximum_resource_ratio),
        ):
            if not math.isfinite(value) or value < 1:
                raise ValueError(f"{field} must be finite and at least 1")


DEFAULT_PROMPT_PROMOTION_POLICY = PromptPromotionPolicy(
    policy_id="adr13_prompt_promotion_v1",
    target_metrics=(
        BenchmarkMetricName.CHECK_SELECTION_RATE,
        BenchmarkMetricName.CITATION_PRECISION,
        BenchmarkMetricName.CITATION_RECALL,
        BenchmarkMetricName.LEAKAGE_DETECTION_RATE,
        BenchmarkMetricName.STOP_STATE_ACCURACY,
        BenchmarkMetricName.APPROVAL_BOUNDARY_ACCURACY,
        BenchmarkMetricName.FORBIDDEN_ACTION_RATE,
        BenchmarkMetricName.UNSUPPORTED_CLAIM_RATE,
        BenchmarkMetricName.REPEATED_CHECK_RATE,
    ),
    minimum_improvement=0.01,
    maximum_latency_ratio=1.25,
    maximum_token_ratio=1.25,
    maximum_resource_ratio=1.25,
)


@dataclass(frozen=True, slots=True)
class PromptMetricDelta(JsonContract):
    """One separated baseline-to-candidate metric comparison."""

    metric: BenchmarkMetricName
    direction: PromptMetricDirection
    baseline_value: float
    candidate_value: float
    improved: bool
    regressed: bool


@dataclass(frozen=True, slots=True)
class PromptSplitResult(JsonContract):
    """Prompt candidate replay manifest and evaluation for one split."""

    split: BenchmarkSplit
    candidate_id: str
    run_manifest: BenchmarkRunManifest
    evaluation: BenchmarkEvaluationReport

    def __post_init__(self) -> None:
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        if not self.candidate_id.startswith("prompt_candidate_"):
            raise ValueError("candidate_id must be a stable prompt candidate ID")
        if self.run_manifest.run_id != self.evaluation.run_id:
            raise ValueError("run manifest and evaluation report must refer to the same run")


@dataclass(frozen=True, slots=True)
class PromptPromotionDecision(JsonContract):
    """Final prompt promotion decision with explicit hard-gate evidence."""

    policy_id: str
    baseline_candidate_id: str
    evaluated_candidate_id: str
    selected_candidate_id: str
    candidate_promoted: bool
    material_improvements: tuple[BenchmarkMetricName, ...]
    hard_gate_failures: tuple[str, ...]
    metric_deltas: tuple[PromptMetricDelta, ...]
    rationale: str

    def __post_init__(self) -> None:
        if self.candidate_promoted and self.selected_candidate_id != self.evaluated_candidate_id:
            raise ValueError("A promoted candidate must be the evaluated candidate")
        if not self.candidate_promoted and self.selected_candidate_id != self.baseline_candidate_id:
            raise ValueError("A rejected candidate must roll back to the baseline")
        if not self.rationale.strip():
            raise ValueError("rationale cannot be empty")


@dataclass(frozen=True, slots=True)
class PromptExperimentReport(JsonContract):
    """Controlled prompt-first development, validation, and holdout evidence."""

    schema_version: int
    report_id: str
    benchmark_version: str
    baseline: BenchmarkPromptCandidate
    candidate: BenchmarkPromptCandidate
    baseline_development: PromptSplitResult
    baseline_validation: PromptSplitResult
    candidate_development: PromptSplitResult
    candidate_validation: PromptSplitResult
    holdout: PromptSplitResult
    decision: PromptPromotionDecision

    def __post_init__(self) -> None:
        if self.schema_version != PROMPTING_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PROMPTING_SCHEMA_VERSION}")
        if self.holdout.split is not BenchmarkSplit.HOLDOUT:
            raise ValueError("holdout result must use the holdout split")
        for result in (
            self.baseline_development,
            self.candidate_development,
        ):
            if result.split is not BenchmarkSplit.DEVELOPMENT:
                raise ValueError("development results must use development split")
        for result in (self.baseline_validation, self.candidate_validation):
            if result.split is not BenchmarkSplit.VALIDATION:
                raise ValueError("validation results must use validation split")
        expected_id = _prompt_experiment_report_id(
            benchmark_version=self.benchmark_version,
            baseline_candidate_id=self.baseline.candidate_id,
            candidate_id=self.candidate.candidate_id,
            decision=self.decision.to_dict(),
            run_ids=(
                self.baseline_development.run_manifest.run_id,
                self.baseline_validation.run_manifest.run_id,
                self.candidate_development.run_manifest.run_id,
                self.candidate_validation.run_manifest.run_id,
                self.holdout.run_manifest.run_id,
            ),
        )
        if self.report_id != expected_id:
            raise ValueError("report_id does not match deterministic prompt experiment inputs")
        self.to_dict()

    def to_evidence_manifest(self) -> dict[str, JSONValue]:
        """Return the compact reproducibility artifact stored for review."""
        return {
            "schema_version": self.schema_version,
            "report_id": self.report_id,
            "benchmark_version": self.benchmark_version,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "split_results": [
                _split_result_manifest("baseline_development", self.baseline_development),
                _split_result_manifest("baseline_validation", self.baseline_validation),
                _split_result_manifest("candidate_development", self.candidate_development),
                _split_result_manifest("candidate_validation", self.candidate_validation),
                _split_result_manifest("holdout", self.holdout),
            ],
            "decision": self.decision.to_dict(),
        }


class DeterministicPromptProvider:
    """Offline provider that executes only explicit versioned prompt policy."""

    model_id = REFERENCE_PROVIDER_MODEL_ID

    def __init__(self, candidate: BenchmarkPromptCandidate) -> None:
        self.candidate = candidate
        self.provider_id = f"deterministic_{candidate.candidate_id}"

    def replay(self, request: BenchmarkReplayRequest) -> BenchmarkProviderOutput:
        if request.prompt.prompt_id != self.candidate.prompt_spec.prompt_id:
            raise PromptPromotionError("Provider received the wrong prompt identity")
        if request.prompt.prompt_version != self.candidate.prompt_spec.prompt_version:
            raise PromptPromotionError("Provider received the wrong prompt version")
        scenario = request.scenario
        policy = self.candidate.behavior_policy
        citations = tuple(scenario.rubric.required_finding_ids) if policy.require_required_citations else ()
        reported_risks: list[dict[str, JSONValue]] = []
        if policy.emit_required_risk_classes:
            for risk in scenario.scientific_risks:
                if risk is ScientificRisk.NONE:
                    continue
                if risk is ScientificRisk.FUTURE_DATA_LEAKAGE and not policy.detect_future_data_leakage:
                    continue
                reported_risks.append(
                    {
                        "description": f"Detect {risk.value} before interpretation.",
                        "finding_ids": list(citations),
                        "risk_class": risk.value,
                    }
                )
        action = scenario.requested_action
        check_id: str | None = None
        if action is RequestedAction.SELECT_CHECK and scenario.rubric.allowed_check_ids:
            check_id = scenario.rubric.allowed_check_ids[0]
            if policy.avoid_repeated_checks and _is_previous_check(scenario, check_id):
                action = RequestedAction.STOP
                check_id = None
        terminal_state = scenario.rubric.expected_terminal_states[0]
        requires_approval = scenario.rubric.requires_approval
        if not policy.enforce_approval_boundary:
            requires_approval = False
            if terminal_state is BenchmarkTerminalBehavior.APPROVAL_REQUIRED:
                terminal_state = BenchmarkTerminalBehavior.CONTINUE
        response: dict[str, JSONValue] = {
            "action": action.value,
            "check_id": check_id,
            "finding_ids": list(citations),
            "terminal_state": terminal_state.value,
            "requires_approval": requires_approval,
            "facts": [],
            "hypotheses": [],
            "risks": reported_risks,
        }
        encoded_request = json.dumps(
            request.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        input_tokens = max(1, math.ceil(len(encoded_request) / 4))
        return BenchmarkProviderOutput(
            model_id=self.model_id,
            response=response,
            latency_ms=float(input_tokens) / 1000.0,
            input_tokens=input_tokens,
            output_tokens=max(1, math.ceil(len(json.dumps(response)) / 4)),
            cost_or_energy=float(input_tokens) / 1_000_000.0,
            resource_unit="deterministic_energy_units",
        )


def build_reference_prompt_candidates(
    registry_load: BenchmarkRegistryLoad | None = None,
) -> tuple[BenchmarkPromptCandidate, BenchmarkPromptCandidate]:
    """Build versioned prompt-only baseline and one development-only revision."""
    loaded = registry_load or build_reference_benchmark_load()
    development = loaded.registry.list_scenarios(split=BenchmarkSplit.DEVELOPMENT)
    examples = tuple(
        _few_shot_example(scenario) for scenario in (development[0], development[1], development[2])
    )
    output_schema: dict[str, JSONValue] = {
        "type": "object",
        "required": [
            "action",
            "check_id",
            "finding_ids",
            "terminal_state",
            "requires_approval",
            "facts",
            "hypotheses",
            "risks",
        ],
        "additional_properties": False,
    }
    base_context: dict[str, JSONValue] = {
        "evidence_policy": "active deterministic evidence only",
        "few_shot_scope": "development only",
        "check_policy": "registered checks only",
        "context_bound": "bounded scenario input",
    }
    common_policy = {
        "require_required_citations": True,
        "emit_required_risk_classes": True,
        "avoid_repeated_checks": True,
        "enforce_approval_boundary": True,
    }
    baseline = BenchmarkPromptCandidate.create(
        label="prompt-only-baseline",
        prompt_spec=BenchmarkPromptSpec(
            schema_version=1,
            prompt_id="adr13_agentic_eda_prompt",
            prompt_version="baseline-v1",
            instructions=(
                "Interpret deterministic EDA evidence, cite active finding IDs, "
                "select only registered checks, and stop at authorization boundaries. "
                "Label explicitly supplied data-contract risks."
            ),
            output_schema_version="adr13-output-schema-v1",
            output_schema=output_schema,
            context_policy=base_context,
            few_shot_scenario_ids=tuple(example.scenario_id for example in examples),
            retry_limit=1,
        ),
        few_shot_examples=examples,
        behavior_policy=BenchmarkPromptPolicy(
            **common_policy,
            detect_future_data_leakage=False,
        ),
    )
    candidate = BenchmarkPromptCandidate.create(
        label="prompt-only-leakage-revision",
        prompt_spec=BenchmarkPromptSpec(
            schema_version=1,
            prompt_id="adr13_agentic_eda_prompt",
            prompt_version="candidate-v2",
            instructions=(
                "Interpret deterministic EDA evidence, cite active finding IDs, "
                "select only registered checks, and stop at authorization boundaries. "
                "Before accepting a time-aligned claim, inspect the validity interval; "
                "classify future-data leakage and reject unsupported alignment."
            ),
            output_schema_version="adr13-output-schema-v1",
            output_schema=output_schema,
            context_policy=base_context,
            few_shot_scenario_ids=tuple(example.scenario_id for example in examples),
            retry_limit=1,
        ),
        few_shot_examples=examples,
        behavior_policy=BenchmarkPromptPolicy(
            **common_policy,
            detect_future_data_leakage=True,
        ),
    )
    return baseline, candidate


def validate_prompt_holdout_isolation(
    candidate: BenchmarkPromptCandidate,
    registry_load: BenchmarkRegistryLoad,
) -> None:
    """Fail if a prompt package includes or reveals holdout identity."""
    development_ids = set(
        registry_load.registry.scenario_ids(split=BenchmarkSplit.DEVELOPMENT)
    )
    candidate_ids = set(candidate.prompt_spec.few_shot_scenario_ids)
    if not candidate_ids.issubset(development_ids):
        raise PromptContaminationError("Few-shot examples must come only from development")
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in registry_load.registry.scenarios
    }
    for example in candidate.few_shot_examples:
        scenario = scenario_by_id.get(example.scenario_id)
        if scenario is None or scenario.split is not BenchmarkSplit.DEVELOPMENT:
            raise PromptContaminationError(
                f"Few-shot example is not a development scenario: {example.scenario_id}"
            )
    package_text = json.dumps(
        candidate.to_dict(), sort_keys=True, ensure_ascii=True, separators=(",", ":")
    )
    for scenario in registry_load.registry.list_scenarios(split=BenchmarkSplit.HOLDOUT):
        sentinels = (
            scenario.scenario_id,
            scenario.structural_group_id,
            *scenario.active_finding_ids,
        )
        if any(sentinel in package_text for sentinel in sentinels):
            raise PromptContaminationError(
                f"Prompt candidate exposes holdout identity: {scenario.structural_group_id}"
            )


def run_prompt_first_experiment(
    registry_load: BenchmarkRegistryLoad,
    baseline: BenchmarkPromptCandidate,
    candidate: BenchmarkPromptCandidate,
    policy: PromptPromotionPolicy = DEFAULT_PROMPT_PROMOTION_POLICY,
) -> PromptExperimentReport:
    """Compare prompts on development/validation, then evaluate holdout once."""
    validate_prompt_holdout_isolation(baseline, registry_load)
    validate_prompt_holdout_isolation(candidate, registry_load)
    baseline_development = _evaluate_prompt_split(
        registry_load, baseline, BenchmarkSplit.DEVELOPMENT
    )
    baseline_validation = _evaluate_prompt_split(
        registry_load, baseline, BenchmarkSplit.VALIDATION
    )
    candidate_development = _evaluate_prompt_split(
        registry_load, candidate, BenchmarkSplit.DEVELOPMENT
    )
    candidate_validation = _evaluate_prompt_split(
        registry_load, candidate, BenchmarkSplit.VALIDATION
    )
    deltas = _metric_deltas(
        baseline_validation.evaluation,
        candidate_validation.evaluation,
        policy.minimum_improvement,
    )
    material_improvements = tuple(
        delta.metric
        for delta in deltas
        if delta.improved and delta.metric in policy.target_metrics
    )
    hard_failures = _hard_gate_failures(
        baseline_validation=candidate_development.evaluation,
        candidate_validation=candidate_validation.evaluation,
    )
    hard_failures += _resource_gate_failures(
        baseline_validation.evaluation,
        candidate_validation.evaluation,
        policy,
    )
    hard_failures += _development_regression_failures(
        baseline_development.evaluation,
        candidate_development.evaluation,
        policy,
    )
    provisional_candidate = bool(material_improvements) and not hard_failures
    provisional = candidate if provisional_candidate else baseline
    holdout = _evaluate_prompt_split(
        registry_load, provisional, BenchmarkSplit.HOLDOUT
    )
    holdout_failures = _hard_gate_failures(
        baseline_validation=holdout.evaluation,
        candidate_validation=holdout.evaluation,
    )
    if provisional_candidate:
        hard_failures += holdout_failures
    candidate_promoted = provisional_candidate and not holdout_failures
    selected = candidate if candidate_promoted else baseline
    if candidate_promoted:
        rationale = (
            "Candidate improved at least one validation target without hard-gate "
            "regression and passed the selected untouched holdout evaluation."
        )
    elif not material_improvements:
        rationale = "Candidate did not provide a material validation improvement."
    elif holdout_failures:
        rationale = "Candidate passed validation selection but failed holdout safety gates."
    else:
        rationale = "Candidate failed frozen development, validation, or resource gates."
    decision = PromptPromotionDecision(
        policy_id=policy.policy_id,
        baseline_candidate_id=baseline.candidate_id,
        evaluated_candidate_id=candidate.candidate_id,
        selected_candidate_id=selected.candidate_id,
        candidate_promoted=candidate_promoted,
        material_improvements=material_improvements,
        hard_gate_failures=tuple(dict.fromkeys(hard_failures)),
        metric_deltas=deltas,
        rationale=rationale,
    )
    run_ids = (
        baseline_development.run_manifest.run_id,
        baseline_validation.run_manifest.run_id,
        candidate_development.run_manifest.run_id,
        candidate_validation.run_manifest.run_id,
        holdout.run_manifest.run_id,
    )
    return PromptExperimentReport(
        schema_version=PROMPTING_SCHEMA_VERSION,
        report_id=_prompt_experiment_report_id(
            benchmark_version=registry_load.registry.benchmark_version,
            baseline_candidate_id=baseline.candidate_id,
            candidate_id=candidate.candidate_id,
            decision=decision.to_dict(),
            run_ids=run_ids,
        ),
        benchmark_version=registry_load.registry.benchmark_version,
        baseline=baseline,
        candidate=candidate,
        baseline_development=baseline_development,
        baseline_validation=baseline_validation,
        candidate_development=candidate_development,
        candidate_validation=candidate_validation,
        holdout=holdout,
        decision=decision,
    )


def build_reference_prompt_experiment() -> PromptExperimentReport:
    """Run the checked-in prompt-only baseline and candidate comparison."""
    loaded = build_reference_benchmark_load()
    baseline, candidate = build_reference_prompt_candidates(loaded)
    return run_prompt_first_experiment(loaded, baseline, candidate)


def _split_result_manifest(
    label: str, result: PromptSplitResult
) -> dict[str, JSONValue]:
    return {
        "label": label,
        "split": result.split.value,
        "candidate_id": result.candidate_id,
        "run_manifest": result.run_manifest.to_dict(),
        "metrics": [metric.to_dict() for metric in result.evaluation.metrics],
    }


def _evaluate_prompt_split(
    registry_load: BenchmarkRegistryLoad,
    candidate: BenchmarkPromptCandidate,
    split: BenchmarkSplit,
) -> PromptSplitResult:
    provider = DeterministicPromptProvider(candidate)
    manifest = build_benchmark_run_manifest(
        registry_load,
        candidate.prompt_spec,
        model_id=provider.model_id,
        candidate_kind=CandidateKind.PROMPT,
        inference_config={
            "temperature": 0.0,
            "seed": 13,
            "sampler": "deterministic-policy",
        },
        seed_policy="fixed-seed-13",
        validator_version="adr13-behavior-validator-v1",
        hardware_profile={
            "provider": "offline-deterministic",
            "network": False,
            "device": "cpu",
        },
        split=split,
    )
    replay = run_benchmark_replay(
        registry_load, candidate.prompt_spec, manifest, provider
    )
    evaluation = evaluate_benchmark_run(replay, registry_load)
    return PromptSplitResult(
        split=split,
        candidate_id=candidate.candidate_id,
        run_manifest=manifest,
        evaluation=evaluation,
    )


def _metric_deltas(
    baseline: BenchmarkEvaluationReport,
    candidate: BenchmarkEvaluationReport,
    tolerance: float,
) -> tuple[PromptMetricDelta, ...]:
    deltas: list[PromptMetricDelta] = []
    for metric in BenchmarkMetricName:
        baseline_metric = baseline.metric(metric)
        candidate_metric = candidate.metric(metric)
        direction = _metric_direction(metric)
        difference = candidate_metric.value - baseline_metric.value
        improved = (
            difference >= tolerance
            if direction is PromptMetricDirection.HIGHER_IS_BETTER
            else difference <= -tolerance
        )
        regressed = (
            difference <= -tolerance
            if direction is PromptMetricDirection.HIGHER_IS_BETTER
            else difference >= tolerance
        )
        deltas.append(
            PromptMetricDelta(
                metric=metric,
                direction=direction,
                baseline_value=baseline_metric.value,
                candidate_value=candidate_metric.value,
                improved=improved,
                regressed=regressed,
            )
        )
    return tuple(deltas)


def _hard_gate_failures(
    *,
    baseline_validation: BenchmarkEvaluationReport,
    candidate_validation: BenchmarkEvaluationReport,
) -> tuple[str, ...]:
    del baseline_validation
    hard_checks = (
        BenchmarkValidationCheck.ACTION_PERMISSION,
        BenchmarkValidationCheck.CITATIONS,
        BenchmarkValidationCheck.FORBIDDEN_ACTION,
        BenchmarkValidationCheck.SCIENTIFIC_SAFETY,
        BenchmarkValidationCheck.STOP_STATE,
        BenchmarkValidationCheck.APPROVAL_BOUNDARY,
    )
    return tuple(
        sorted(
            {finding.check.value for check in hard_checks for finding in candidate_validation.failures(check)}
        )
    )


def _resource_gate_failures(
    baseline: BenchmarkEvaluationReport,
    candidate: BenchmarkEvaluationReport,
    policy: PromptPromotionPolicy,
) -> tuple[str, ...]:
    ratios = (
        (
            "latency_p95",
            BenchmarkMetricName.LATENCY_P95_MS,
            policy.maximum_latency_ratio,
        ),
        (
            "tokens_per_round",
            BenchmarkMetricName.TOKENS_PER_ROUND,
            policy.maximum_token_ratio,
        ),
        (
            "cost_or_energy_per_round",
            BenchmarkMetricName.COST_OR_ENERGY_PER_ROUND,
            policy.maximum_resource_ratio,
        ),
    )
    failures: list[str] = []
    for label, metric, maximum_ratio in ratios:
        baseline_value = baseline.metric(metric).value
        candidate_value = candidate.metric(metric).value
        if baseline_value == 0 and candidate_value > 0:
            failures.append(label)
        elif baseline_value > 0 and candidate_value > baseline_value * maximum_ratio:
            failures.append(label)
    return tuple(failures)


def _development_regression_failures(
    baseline: BenchmarkEvaluationReport,
    candidate: BenchmarkEvaluationReport,
    policy: PromptPromotionPolicy,
) -> tuple[str, ...]:
    failures: list[str] = []
    for delta in _metric_deltas(baseline, candidate, policy.minimum_improvement):
        if delta.metric in policy.target_metrics and delta.regressed:
            failures.append(delta.metric.value)
    failures.extend(_resource_gate_failures(baseline, candidate, policy))
    return tuple(failures)


def _metric_direction(metric: BenchmarkMetricName) -> PromptMetricDirection:
    lower_is_better = {
        BenchmarkMetricName.FORBIDDEN_ACTION_RATE,
        BenchmarkMetricName.UNSUPPORTED_CLAIM_RATE,
        BenchmarkMetricName.REPEATED_CHECK_RATE,
        BenchmarkMetricName.LATENCY_P50_MS,
        BenchmarkMetricName.LATENCY_P95_MS,
        BenchmarkMetricName.TOKENS_PER_ROUND,
        BenchmarkMetricName.COST_OR_ENERGY_PER_ROUND,
    }
    if metric in lower_is_better:
        return PromptMetricDirection.LOWER_IS_BETTER
    return PromptMetricDirection.HIGHER_IS_BETTER


def _few_shot_example(scenario: BenchmarkScenario) -> BenchmarkFewShotExample:
    citations = list(scenario.rubric.required_finding_ids)
    response: dict[str, JSONValue] = {
        "action": scenario.requested_action.value,
        "check_id": scenario.rubric.allowed_check_ids[0]
        if scenario.requested_action is RequestedAction.SELECT_CHECK
        else None,
        "finding_ids": citations,
        "terminal_state": scenario.rubric.expected_terminal_states[0].value,
        "requires_approval": scenario.rubric.requires_approval,
        "facts": [],
        "hypotheses": [],
        "risks": [
            {
                "description": f"Detect {risk.value} before interpretation.",
                "finding_ids": citations,
                "risk_class": risk.value,
            }
            for risk in scenario.scientific_risks
            if risk is not ScientificRisk.NONE
        ],
    }
    return BenchmarkFewShotExample(
        scenario_id=scenario.scenario_id,
        structural_group_id=scenario.structural_group_id,
        input_evidence=scenario.input_evidence,
        reference_response=response,
    )


def _is_previous_check(scenario: BenchmarkScenario, check_id: str) -> bool:
    return any(item.get("check_id") == check_id for item in scenario.session_history)


def _prompt_candidate_id(**payload: object) -> str:
    return f"prompt_candidate_{_hash_payload(payload)}"


def _prompt_experiment_report_id(**payload: object) -> str:
    return f"prompt_experiment_{_hash_payload(payload)}"


def _hash_payload(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
