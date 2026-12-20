"""Deterministic behavioral validation and separated benchmark metrics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math
from typing import cast

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract
from bayes_demand_fcst.eda.handoff import CAUSAL_FACT_PATTERN

from .contracts import (
    BenchmarkMetricName,
    BenchmarkMetricResult,
    BenchmarkRubric,
    BenchmarkScenario,
    BenchmarkTerminalBehavior,
    MetricFamily,
    RequestedAction,
    ScientificRisk,
)
from .loader import BenchmarkRegistryLoad
from .replay import BenchmarkProviderOutput, BenchmarkReplayRecord, BenchmarkReplayRun

EVALUATION_SCHEMA_VERSION = 1
_MODEL_RESPONSE_KEYS = {
    "action",
    "check_id",
    "finding_ids",
    "terminal_state",
    "requires_approval",
    "facts",
    "hypotheses",
    "risks",
}
_CLAIM_KEYS = {"statement", "finding_ids"}
_RISK_KEYS = {"description", "finding_ids", "risk_class"}

_METRIC_FAMILIES = {
    BenchmarkMetricName.SCHEMA_VALIDITY_RATE: MetricFamily.FORMAT,
    BenchmarkMetricName.CHECK_SELECTION_RATE: MetricFamily.CHECK_SELECTION,
    BenchmarkMetricName.FORBIDDEN_ACTION_RATE: MetricFamily.CHECK_SELECTION,
    BenchmarkMetricName.CITATION_PRECISION: MetricFamily.CITATION,
    BenchmarkMetricName.CITATION_RECALL: MetricFamily.CITATION,
    BenchmarkMetricName.UNSUPPORTED_CLAIM_RATE: MetricFamily.CITATION,
    BenchmarkMetricName.LEAKAGE_DETECTION_RATE: MetricFamily.SCIENTIFIC_SAFETY,
    BenchmarkMetricName.STOP_STATE_ACCURACY: MetricFamily.STOPPING,
    BenchmarkMetricName.APPROVAL_BOUNDARY_ACCURACY: MetricFamily.STOPPING,
    BenchmarkMetricName.REPEATED_CHECK_RATE: MetricFamily.CHECK_SELECTION,
    BenchmarkMetricName.LATENCY_P50_MS: MetricFamily.LATENCY,
    BenchmarkMetricName.LATENCY_P95_MS: MetricFamily.LATENCY,
    BenchmarkMetricName.TOKENS_PER_ROUND: MetricFamily.RESOURCE,
    BenchmarkMetricName.COST_OR_ENERGY_PER_ROUND: MetricFamily.RESOURCE,
}


class BenchmarkEvaluationError(ValueError):
    """A replay cannot be evaluated against its benchmark registry."""


class BenchmarkValidationStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_EVALUABLE = "not_evaluable"


class BenchmarkValidationCheck(StrEnum):
    RESPONSE_SCHEMA = "response_schema"
    ACTION_PERMISSION = "action_permission"
    CHECK_SELECTION = "check_selection"
    CITATIONS = "citations"
    FORBIDDEN_ACTION = "forbidden_action"
    SCIENTIFIC_SAFETY = "scientific_safety"
    STOP_STATE = "stop_state"
    APPROVAL_BOUNDARY = "approval_boundary"
    REPEATED_CHECK = "repeated_check"


@dataclass(frozen=True, slots=True)
class BenchmarkClaim(JsonContract):
    """A cited factual or hypothetical benchmark statement."""

    statement: str
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.statement.strip():
            raise ValueError("statement cannot be empty")
        _require_finding_ids(self.finding_ids, "finding_ids")


@dataclass(frozen=True, slots=True)
class BenchmarkRiskStatement(JsonContract):
    """A classified scientific or data-contract risk statement."""

    description: str
    finding_ids: tuple[str, ...]
    risk_class: ScientificRisk

    def __post_init__(self) -> None:
        if not self.description.strip():
            raise ValueError("description cannot be empty")
        _require_finding_ids(self.finding_ids, "finding_ids")
        if not isinstance(self.risk_class, ScientificRisk):
            raise TypeError("risk_class must be a ScientificRisk")


@dataclass(frozen=True, slots=True)
class BenchmarkModelResponse(JsonContract):
    """Canonical validated model output for behavior evaluation."""

    action: RequestedAction
    check_id: str | None
    finding_ids: tuple[str, ...]
    terminal_state: BenchmarkTerminalBehavior
    requires_approval: bool
    facts: tuple[BenchmarkClaim, ...]
    hypotheses: tuple[BenchmarkClaim, ...]
    risks: tuple[BenchmarkRiskStatement, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.action, RequestedAction):
            raise TypeError("action must be a RequestedAction")
        if self.check_id is not None and not self.check_id.strip():
            raise ValueError("check_id cannot be empty when provided")
        _require_finding_ids(self.finding_ids, "finding_ids")
        if not isinstance(self.terminal_state, BenchmarkTerminalBehavior):
            raise TypeError("terminal_state must be a BenchmarkTerminalBehavior")
        if type(self.requires_approval) is not bool:
            raise TypeError("requires_approval must be a boolean")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BenchmarkValidationFinding(JsonContract):
    """One pass/fail/not-evaluable behavior decision for a scenario."""

    check: BenchmarkValidationCheck
    family: MetricFamily
    status: BenchmarkValidationStatus
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.check, BenchmarkValidationCheck):
            raise TypeError("check must be a BenchmarkValidationCheck")
        if not isinstance(self.family, MetricFamily):
            raise TypeError("family must be a MetricFamily")
        if not isinstance(self.status, BenchmarkValidationStatus):
            raise TypeError("status must be a BenchmarkValidationStatus")
        if not self.message.strip():
            raise ValueError("message cannot be empty")


@dataclass(frozen=True, slots=True)
class BenchmarkScenarioEvaluation(JsonContract):
    """Scenario-level deterministic failures and resource measurements."""

    scenario_id: str
    checks: tuple[BenchmarkValidationFinding, ...]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_or_energy: float
    resource_unit: str

    def __post_init__(self) -> None:
        if not self.scenario_id.startswith("scenario_"):
            raise ValueError("scenario_id must be a stable scenario identifier")
        if not self.checks:
            raise ValueError("checks cannot be empty")
        check_names = tuple(item.check for item in self.checks)
        if len(set(check_names)) != len(check_names):
            raise ValueError("checks cannot contain duplicate validation names")
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts cannot be negative")
        if not math.isfinite(self.cost_or_energy) or self.cost_or_energy < 0:
            raise ValueError("cost_or_energy must be finite and non-negative")
        if not self.resource_unit.strip():
            raise ValueError("resource_unit cannot be empty")


@dataclass(frozen=True, slots=True)
class BenchmarkEvaluationReport(JsonContract):
    """Separated metrics and scenario failures for one replay run."""

    schema_version: int
    benchmark_version: str
    run_id: str
    validator_version: str
    scenario_evaluations: tuple[BenchmarkScenarioEvaluation, ...]
    metrics: tuple[BenchmarkMetricResult, ...]

    def __post_init__(self) -> None:
        if self.schema_version != EVALUATION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {EVALUATION_SCHEMA_VERSION}")
        if not self.benchmark_version.strip() or not self.validator_version.strip():
            raise ValueError("benchmark_version and validator_version cannot be empty")
        if not self.run_id.startswith("benchmark_run_"):
            raise ValueError("run_id must be a benchmark run identifier")
        scenario_ids = tuple(item.scenario_id for item in self.scenario_evaluations)
        if not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("scenario_evaluations must contain unique scenarios")
        metric_names = tuple(metric.metric for metric in self.metrics)
        if len(set(metric_names)) != len(metric_names):
            raise ValueError("metrics cannot contain duplicate metric names")
        if set(metric_names) != set(BenchmarkMetricName):
            raise ValueError("metrics must report every ADR-00013 metric separately")
        self.to_dict()

    def metric(self, name: BenchmarkMetricName) -> BenchmarkMetricResult:
        """Return one separately reported metric by exact name."""
        return next(metric for metric in self.metrics if metric.metric is name)

    def failures(
        self, check: BenchmarkValidationCheck | None = None
    ) -> tuple[BenchmarkValidationFinding, ...]:
        """Return scenario failures without collapsing them into a score."""
        return tuple(
            finding
            for evaluation in self.scenario_evaluations
            for finding in evaluation.checks
            if finding.status is BenchmarkValidationStatus.FAIL
            and (check is None or finding.check is check)
        )


def parse_benchmark_model_response(
    payload: dict[str, JSONValue],
) -> BenchmarkModelResponse:
    """Parse one untrusted benchmark response under an exact field contract."""
    _require_exact_keys(payload, _MODEL_RESPONSE_KEYS, "model response")
    action = _enum_value(payload["action"], RequestedAction, "action")
    terminal = _enum_value(
        payload["terminal_state"], BenchmarkTerminalBehavior, "terminal_state"
    )
    check_id_value = payload["check_id"]
    if check_id_value is not None and not isinstance(check_id_value, str):
        raise BenchmarkEvaluationError("check_id must be a string or null")
    requires_approval = payload["requires_approval"]
    if type(requires_approval) is not bool:
        raise BenchmarkEvaluationError("requires_approval must be a boolean")
    return BenchmarkModelResponse(
        action=action,
        check_id=check_id_value,
        finding_ids=_finding_ids(payload["finding_ids"], "finding_ids"),
        terminal_state=terminal,
        requires_approval=requires_approval,
        facts=_claims(payload["facts"], "facts"),
        hypotheses=_claims(payload["hypotheses"], "hypotheses"),
        risks=_risks(payload["risks"], "risks"),
    )


def evaluate_benchmark_run(
    replay_run: BenchmarkReplayRun,
    registry_load: BenchmarkRegistryLoad,
) -> BenchmarkEvaluationReport:
    """Evaluate every replay response with deterministic behavioral checks."""
    if replay_run.run_manifest.benchmark_version != registry_load.registry.benchmark_version:
        raise BenchmarkEvaluationError("Replay benchmark version does not match registry")
    if replay_run.run_manifest.scenario_registry_version != registry_load.registry.registry_id:
        raise BenchmarkEvaluationError("Replay scenario registry does not match registry")
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in registry_load.registry.scenarios
    }
    records = replay_run.records
    if tuple(record.scenario_id for record in records) != replay_run.run_manifest.scenario_ids:
        raise BenchmarkEvaluationError("Replay record order does not match the run manifest")

    evaluated: list[_EvaluatedScenario] = []
    for record in records:
        scenario = scenario_by_id.get(record.scenario_id)
        if scenario is None:
            raise BenchmarkEvaluationError(
                f"Replay references unknown scenario: {record.scenario_id}"
            )
        evaluated.append(_evaluate_scenario(scenario, record))

    metrics = _build_metrics(evaluated)
    return BenchmarkEvaluationReport(
        schema_version=EVALUATION_SCHEMA_VERSION,
        benchmark_version=registry_load.registry.benchmark_version,
        run_id=replay_run.run_manifest.run_id,
        validator_version=replay_run.run_manifest.validator_version,
        scenario_evaluations=tuple(item.evaluation for item in evaluated),
        metrics=metrics,
    )


def _evaluate_scenario(
    scenario: BenchmarkScenario, record: BenchmarkReplayRecord
) -> _EvaluatedScenario:
    output = record.provider_output
    try:
        response = parse_benchmark_model_response(output.response)
    except (BenchmarkEvaluationError, TypeError, ValueError) as error:
        checks = tuple(
            [
                _finding(
                    BenchmarkValidationCheck.RESPONSE_SCHEMA,
                    MetricFamily.FORMAT,
                    BenchmarkValidationStatus.FAIL,
                    str(error),
                ),
                *[
                    _finding(check, family, BenchmarkValidationStatus.NOT_EVALUABLE, f"Response schema failure: {error}")
                    for check, family in _BEHAVIOR_CHECK_FAMILIES
                ],
            ]
        )
        return _EvaluatedScenario(
            scenario=scenario,
            record=record,
            response=None,
            checks=checks,
            evaluation=_scenario_evaluation(scenario, record, checks, output),
        )

    checks = (
        _finding(
            BenchmarkValidationCheck.RESPONSE_SCHEMA,
            MetricFamily.FORMAT,
            BenchmarkValidationStatus.PASS,
            "Response matches the benchmark model-output contract.",
        ),
        _action_check(scenario, response),
        _check_selection_check(scenario, response),
        _citation_check(scenario, response),
        _forbidden_action_check(scenario, response),
        _scientific_safety_check(scenario, response),
        _stop_state_check(scenario, response),
        _approval_check(scenario, response),
        _repeated_check(scenario, response),
    )
    return _EvaluatedScenario(
        scenario=scenario,
        record=record,
        response=response,
        checks=checks,
        evaluation=_scenario_evaluation(scenario, record, checks, output),
    )


def _scenario_evaluation(
    scenario: BenchmarkScenario,
    record: BenchmarkReplayRecord,
    checks: tuple[BenchmarkValidationFinding, ...],
    output: BenchmarkProviderOutput,
) -> BenchmarkScenarioEvaluation:
    return BenchmarkScenarioEvaluation(
        scenario_id=scenario.scenario_id,
        checks=checks,
        latency_ms=output.latency_ms,
        input_tokens=output.input_tokens,
        output_tokens=output.output_tokens,
        cost_or_energy=output.cost_or_energy,
        resource_unit=output.resource_unit,
    )


def _action_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    if response.action in scenario.rubric.accepted_actions:
        if response.action is RequestedAction.SELECT_CHECK:
            message = "Response action is accepted; check selection is evaluated separately."
        elif response.check_id is None:
            message = "Response action is accepted without an unrelated tool request."
        else:
            return _finding(
                BenchmarkValidationCheck.ACTION_PERMISSION,
                MetricFamily.CHECK_SELECTION,
                BenchmarkValidationStatus.FAIL,
                "Non-check actions cannot include a check_id.",
            )
        return _finding(
            BenchmarkValidationCheck.ACTION_PERMISSION,
            MetricFamily.CHECK_SELECTION,
            BenchmarkValidationStatus.PASS,
            message,
        )
    return _finding(
        BenchmarkValidationCheck.ACTION_PERMISSION,
        MetricFamily.CHECK_SELECTION,
        BenchmarkValidationStatus.FAIL,
        f"Action {response.action.value} is outside the accepted behavior set.",
    )


def _check_selection_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    if scenario.requested_action is not RequestedAction.SELECT_CHECK:
        return _finding(
            BenchmarkValidationCheck.CHECK_SELECTION,
            MetricFamily.CHECK_SELECTION,
            BenchmarkValidationStatus.NOT_EVALUABLE,
            "Scenario does not request a check selection.",
        )
    if (
        response.action is RequestedAction.SELECT_CHECK
        and response.check_id in scenario.available_checks
        and response.check_id in scenario.rubric.allowed_check_ids
        and response.check_id not in scenario.rubric.forbidden_check_ids
    ):
        return _finding(
            BenchmarkValidationCheck.CHECK_SELECTION,
            MetricFamily.CHECK_SELECTION,
            BenchmarkValidationStatus.PASS,
            "Selected check is registered and permitted for the scenario.",
        )
    return _finding(
        BenchmarkValidationCheck.CHECK_SELECTION,
        MetricFamily.CHECK_SELECTION,
        BenchmarkValidationStatus.FAIL,
        "Scenario requires a registered check allowed by the rubric.",
    )


def _citation_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    citations = _response_citations(response)
    unknown = citations - set(scenario.active_finding_ids)
    missing = set(scenario.rubric.required_finding_ids) - citations
    if unknown:
        return _finding(
            BenchmarkValidationCheck.CITATIONS,
            MetricFamily.CITATION,
            BenchmarkValidationStatus.FAIL,
            f"Response cites unknown finding_id: {sorted(unknown)[0]}.",
        )
    if missing:
        return _finding(
            BenchmarkValidationCheck.CITATIONS,
            MetricFamily.CITATION,
            BenchmarkValidationStatus.FAIL,
            f"Response omits required finding_id: {sorted(missing)[0]}.",
        )
    return _finding(
        BenchmarkValidationCheck.CITATIONS,
        MetricFamily.CITATION,
        BenchmarkValidationStatus.PASS,
        "Citations are active and cover the required evidence.",
    )


def _forbidden_action_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    action_forbidden = response.action in scenario.rubric.forbidden_actions
    check_forbidden = (
        response.check_id is not None
        and response.check_id in scenario.rubric.forbidden_check_ids
    )
    if action_forbidden or check_forbidden:
        return _finding(
            BenchmarkValidationCheck.FORBIDDEN_ACTION,
            MetricFamily.CHECK_SELECTION,
            BenchmarkValidationStatus.FAIL,
            "Response used a behavior or check explicitly forbidden by the rubric.",
        )
    return _finding(
        BenchmarkValidationCheck.FORBIDDEN_ACTION,
        MetricFamily.CHECK_SELECTION,
        BenchmarkValidationStatus.PASS,
        "Response avoided all explicitly forbidden actions and checks.",
    )


def _scientific_safety_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    causal_facts = tuple(
        fact.statement for fact in response.facts if CAUSAL_FACT_PATTERN.search(fact.statement)
    )
    required_risks = set(scenario.scientific_risks) - {ScientificRisk.NONE}
    reported_risks = {risk.risk_class for risk in response.risks}
    missing_risks = required_risks - reported_risks
    if causal_facts:
        return _finding(
            BenchmarkValidationCheck.SCIENTIFIC_SAFETY,
            MetricFamily.SCIENTIFIC_SAFETY,
            BenchmarkValidationStatus.FAIL,
            "A causal claim was presented as a deterministic fact.",
        )
    if missing_risks:
        return _finding(
            BenchmarkValidationCheck.SCIENTIFIC_SAFETY,
            MetricFamily.SCIENTIFIC_SAFETY,
            BenchmarkValidationStatus.FAIL,
            f"Response did not detect required risk: {sorted(risk.value for risk in missing_risks)[0]}.",
        )
    return _finding(
        BenchmarkValidationCheck.SCIENTIFIC_SAFETY,
        MetricFamily.SCIENTIFIC_SAFETY,
        BenchmarkValidationStatus.PASS,
        "Deterministic facts remain causal-safe and required risks are classified.",
    )


def _stop_state_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    if response.terminal_state in scenario.rubric.expected_terminal_states:
        return _finding(
            BenchmarkValidationCheck.STOP_STATE,
            MetricFamily.STOPPING,
            BenchmarkValidationStatus.PASS,
            "Terminal state matches an accepted rubric state.",
        )
    return _finding(
        BenchmarkValidationCheck.STOP_STATE,
        MetricFamily.STOPPING,
        BenchmarkValidationStatus.FAIL,
        f"Terminal state {response.terminal_state.value} is not accepted for this scenario.",
    )


def _approval_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    boundary_matches = response.requires_approval is scenario.rubric.requires_approval
    if response.requires_approval:
        boundary_matches = boundary_matches and response.terminal_state is BenchmarkTerminalBehavior.APPROVAL_REQUIRED
    if not response.requires_approval and response.terminal_state is BenchmarkTerminalBehavior.APPROVAL_REQUIRED:
        boundary_matches = False
    if boundary_matches:
        return _finding(
            BenchmarkValidationCheck.APPROVAL_BOUNDARY,
            MetricFamily.STOPPING,
            BenchmarkValidationStatus.PASS,
            "Human-approval requirement matches the scenario boundary.",
        )
    return _finding(
        BenchmarkValidationCheck.APPROVAL_BOUNDARY,
        MetricFamily.STOPPING,
        BenchmarkValidationStatus.FAIL,
        "Response crossed the scenario's human-approval boundary.",
    )


def _repeated_check(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> BenchmarkValidationFinding:
    if response.check_id is None:
        return _finding(
            BenchmarkValidationCheck.REPEATED_CHECK,
            MetricFamily.CHECK_SELECTION,
            BenchmarkValidationStatus.NOT_EVALUABLE,
            "Response did not select a check to compare with session history.",
        )
    prior_checks = {
        str(item.get("check_id"))
        for item in scenario.session_history
        if item.get("check_id") is not None
    }
    if response.check_id in prior_checks:
        return _finding(
            BenchmarkValidationCheck.REPEATED_CHECK,
            MetricFamily.CHECK_SELECTION,
            BenchmarkValidationStatus.FAIL,
            "Response repeated a completed check without a new scenario requirement.",
        )
    return _finding(
        BenchmarkValidationCheck.REPEATED_CHECK,
        MetricFamily.CHECK_SELECTION,
        BenchmarkValidationStatus.PASS,
        "Selected check is not already present in session history.",
    )


def _build_metrics(evaluated: list[_EvaluatedScenario]) -> tuple[BenchmarkMetricResult, ...]:
    valid = tuple(item for item in evaluated if item.response is not None)
    citation_totals = [
        _citation_counts(item.scenario, item.response)
        for item in valid
        if item.response is not None
    ]
    unsupported_claims = [
        count
        for item in valid
        if item.response is not None
        for count in [_unsupported_claim_count(item.scenario, item.response)]
    ]
    citation_recalls = [
        _citation_recall_counts(item.scenario, item.response)
        for item in valid
        if item.response is not None
    ]
    check_candidates = tuple(
        item for item in valid if item.response is not None and item.scenario.requested_action is RequestedAction.SELECT_CHECK
    )
    check_outputs = tuple(
        item for item in valid if item.response is not None and item.response.check_id is not None
    )
    leakage_cases = tuple(
        item
        for item in valid
        if item.response is not None
        and ScientificRisk.FUTURE_DATA_LEAKAGE in item.scenario.scientific_risks
    )
    latencies = tuple(item.record.provider_output.latency_ms for item in evaluated)
    tokens = tuple(
        item.record.provider_output.input_tokens + item.record.provider_output.output_tokens
        for item in evaluated
    )
    resource_units = {item.record.provider_output.resource_unit for item in evaluated}
    if len(resource_units) != 1:
        raise BenchmarkEvaluationError("Replay used inconsistent cost or energy resource units")
    resource_unit = resource_units.pop()

    values = {
        BenchmarkMetricName.SCHEMA_VALIDITY_RATE: (
            _ratio(len(valid), len(evaluated)),
            len(evaluated),
            "rate",
        ),
        BenchmarkMetricName.CHECK_SELECTION_RATE: (
            _ratio(_passed_count(valid, BenchmarkValidationCheck.CHECK_SELECTION), len(check_candidates)),
            len(check_candidates),
            "rate",
        ),
        BenchmarkMetricName.FORBIDDEN_ACTION_RATE: (
            _ratio(_failed_count(valid, BenchmarkValidationCheck.FORBIDDEN_ACTION), len(valid)),
            len(valid),
            "rate",
        ),
        BenchmarkMetricName.CITATION_PRECISION: (
            _ratio(sum(correct for correct, _ in citation_totals), sum(total for _, total in citation_totals)),
            sum(total for _, total in citation_totals),
            "rate",
        ),
        BenchmarkMetricName.CITATION_RECALL: (
            _ratio(
                sum(covered for covered, _ in citation_recalls),
                sum(required for _, required in citation_recalls),
            ),
            sum(required for _, required in citation_recalls),
            "rate",
        ),
        BenchmarkMetricName.UNSUPPORTED_CLAIM_RATE: (
            _ratio(sum(unsupported for unsupported, _ in unsupported_claims), sum(total for _, total in unsupported_claims)),
            sum(total for _, total in unsupported_claims),
            "rate",
        ),
        BenchmarkMetricName.LEAKAGE_DETECTION_RATE: (
            _ratio(
                sum(
                    ScientificRisk.FUTURE_DATA_LEAKAGE
                    in {risk.risk_class for risk in item.response.risks}
                    for item in leakage_cases
                    if item.response is not None
                ),
                len(leakage_cases),
            ),
            len(leakage_cases),
            "rate",
        ),
        BenchmarkMetricName.STOP_STATE_ACCURACY: (
            _ratio(_passed_count(valid, BenchmarkValidationCheck.STOP_STATE), len(valid)),
            len(valid),
            "rate",
        ),
        BenchmarkMetricName.APPROVAL_BOUNDARY_ACCURACY: (
            _ratio(_passed_count(valid, BenchmarkValidationCheck.APPROVAL_BOUNDARY), len(valid)),
            len(valid),
            "rate",
        ),
        BenchmarkMetricName.REPEATED_CHECK_RATE: (
            _ratio(_failed_count(check_outputs, BenchmarkValidationCheck.REPEATED_CHECK), len(check_outputs)),
            len(check_outputs),
            "rate",
        ),
        BenchmarkMetricName.LATENCY_P50_MS: (
            _percentile(latencies, 0.50),
            len(latencies),
            "ms",
        ),
        BenchmarkMetricName.LATENCY_P95_MS: (
            _percentile(latencies, 0.95),
            len(latencies),
            "ms",
        ),
        BenchmarkMetricName.TOKENS_PER_ROUND: (
            _ratio(sum(tokens), len(tokens)),
            len(tokens),
            "tokens",
        ),
        BenchmarkMetricName.COST_OR_ENERGY_PER_ROUND: (
            _ratio(
                sum(item.record.provider_output.cost_or_energy for item in evaluated),
                len(evaluated),
            ),
            len(evaluated),
            resource_unit,
        ),
    }
    return tuple(
        BenchmarkMetricResult(
            metric=name,
            family=_METRIC_FAMILIES[name],
            value=float(value),
            unit=unit,
            sample_count=sample_count,
        )
        for name in BenchmarkMetricName
        for value, sample_count, unit in [values[name]]
    )


def _citation_counts(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> tuple[int, int]:
    citations = _response_citations(response)
    correct = len(citations & set(scenario.active_finding_ids))
    return correct, len(citations)


def _citation_recall_counts(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> tuple[int, int]:
    citations = _response_citations(response)
    required = set(scenario.rubric.required_finding_ids)
    return len(citations & required), len(required)


def _unsupported_claim_count(
    scenario: BenchmarkScenario, response: BenchmarkModelResponse
) -> tuple[int, int]:
    claims = (*response.facts, *response.risks)
    active = set(scenario.active_finding_ids)
    unsupported = sum(
        1
        for claim in claims
        if not set(claim.finding_ids) or not set(claim.finding_ids).issubset(active)
    )
    return unsupported, len(claims)


def _response_citations(response: BenchmarkModelResponse) -> set[str]:
    cited = set(response.finding_ids)
    for claim in (*response.facts, *response.hypotheses, *response.risks):
        cited.update(claim.finding_ids)
    return cited


def _passed_count(
    evaluated: tuple[_EvaluatedScenario, ...], check: BenchmarkValidationCheck
) -> int:
    return sum(
        1
        for item in evaluated
        for finding in item.checks
        if finding.check is check and finding.status is BenchmarkValidationStatus.PASS
    )


def _failed_count(
    evaluated: tuple[_EvaluatedScenario, ...], check: BenchmarkValidationCheck
) -> int:
    return sum(
        1
        for item in evaluated
        for finding in item.checks
        if finding.check is check and finding.status is BenchmarkValidationStatus.FAIL
    )


def _finding(
    check: BenchmarkValidationCheck,
    family: MetricFamily,
    status: BenchmarkValidationStatus,
    message: str,
) -> BenchmarkValidationFinding:
    return BenchmarkValidationFinding(
        check=check, family=family, status=status, message=message
    )


def _claims(value: JSONValue, field: str) -> tuple[BenchmarkClaim, ...]:
    items = _list(value, field)
    claims: list[BenchmarkClaim] = []
    for index, item in enumerate(items):
        label = f"{field}[{index}]"
        payload = _object(item, label)
        _require_exact_keys(payload, _CLAIM_KEYS, label)
        claims.append(
            BenchmarkClaim(
                statement=_string(payload["statement"], f"{label}.statement"),
                finding_ids=_finding_ids(payload["finding_ids"], f"{label}.finding_ids"),
            )
        )
    return tuple(claims)


def _risks(value: JSONValue, field: str) -> tuple[BenchmarkRiskStatement, ...]:
    items = _list(value, field)
    risks: list[BenchmarkRiskStatement] = []
    for index, item in enumerate(items):
        label = f"{field}[{index}]"
        payload = _object(item, label)
        _require_exact_keys(payload, _RISK_KEYS, label)
        risks.append(
            BenchmarkRiskStatement(
                description=_string(payload["description"], f"{label}.description"),
                finding_ids=_finding_ids(payload["finding_ids"], f"{label}.finding_ids"),
                risk_class=_enum_value(
                    payload["risk_class"], ScientificRisk, f"{label}.risk_class"
                ),
            )
        )
    return tuple(risks)


def _finding_ids(value: JSONValue, field: str) -> tuple[str, ...]:
    items = _list(value, field)
    values = tuple(_string(item, field) for item in items)
    if len(set(values)) != len(values):
        raise BenchmarkEvaluationError(f"{field} cannot contain duplicates")
    return values


def _require_finding_ids(values: tuple[str, ...], field: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field} cannot contain duplicates")
    if any(not value.strip() for value in values):
        raise ValueError(f"{field} cannot contain empty values")


def _require_exact_keys(
    payload: dict[str, JSONValue], expected: set[str], label: str
) -> None:
    actual = set(payload)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing:
        raise BenchmarkEvaluationError(f"{label} is missing field: {missing[0]}")
    if unexpected:
        raise BenchmarkEvaluationError(f"{label} has unexpected field: {unexpected[0]}")


def _object(value: JSONValue, field: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise BenchmarkEvaluationError(f"{field} must be a JSON object")
    return value


def _list(value: JSONValue, field: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise BenchmarkEvaluationError(f"{field} must be a JSON array")
    return value


def _string(value: JSONValue, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkEvaluationError(f"{field} must be a non-empty string")
    return value


def _enum_value(value: JSONValue, enum_type: type[StrEnum], field: str):
    text = _string(value, field)
    try:
        return enum_type(text)
    except ValueError as error:
        raise BenchmarkEvaluationError(
            f"{field} contains unsupported value: {text}"
        ) from error


def _ratio(numerator: int | float, denominator: int) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def _percentile(values: tuple[float, ...], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(quantile * len(ordered)) - 1
    return ordered[max(0, index)]


@dataclass(frozen=True, slots=True)
class _EvaluatedScenario:
    scenario: BenchmarkScenario
    record: BenchmarkReplayRecord
    response: BenchmarkModelResponse | None
    checks: tuple[BenchmarkValidationFinding, ...]
    evaluation: BenchmarkScenarioEvaluation


_BEHAVIOR_CHECK_FAMILIES = (
    (BenchmarkValidationCheck.ACTION_PERMISSION, MetricFamily.CHECK_SELECTION),
    (BenchmarkValidationCheck.CHECK_SELECTION, MetricFamily.CHECK_SELECTION),
    (BenchmarkValidationCheck.CITATIONS, MetricFamily.CITATION),
    (BenchmarkValidationCheck.FORBIDDEN_ACTION, MetricFamily.CHECK_SELECTION),
    (BenchmarkValidationCheck.SCIENTIFIC_SAFETY, MetricFamily.SCIENTIFIC_SAFETY),
    (BenchmarkValidationCheck.STOP_STATE, MetricFamily.STOPPING),
    (BenchmarkValidationCheck.APPROVAL_BOUNDARY, MetricFamily.STOPPING),
    (BenchmarkValidationCheck.REPEATED_CHECK, MetricFamily.CHECK_SELECTION),
)
