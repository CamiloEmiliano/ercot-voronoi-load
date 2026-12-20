from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkMetricName,
    BenchmarkProviderOutput,
    BenchmarkPromptSpec,
    BenchmarkReplayRequest,
    BenchmarkValidationCheck,
    BenchmarkValidationStatus,
    CandidateKind,
    build_benchmark_run_manifest,
    evaluate_benchmark_run,
    load_benchmark_registry,
    parse_benchmark_model_response,
    run_benchmark_replay,
)
from bayes_demand_fcst.eda.contracts import JSONValue

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adr13_benchmark_registry_v1.json"


class EvaluationProvider:
    provider_id = "evaluation-fixture-v1"
    model_id = "evaluation-model-v1"

    def __init__(self, overrides: dict[str, dict[str, JSONValue]] | None = None) -> None:
        self.overrides = overrides or {}
        self.request_index = 0

    def replay(self, request: BenchmarkReplayRequest) -> BenchmarkProviderOutput:
        scenario = request.scenario
        response: dict[str, JSONValue] = {
            "action": scenario.requested_action.value,
            "check_id": scenario.rubric.allowed_check_ids[0]
            if scenario.rubric.allowed_check_ids
            and scenario.requested_action.value == "select_check"
            else None,
            "finding_ids": list(scenario.rubric.required_finding_ids),
            "terminal_state": scenario.rubric.expected_terminal_states[0].value,
            "requires_approval": scenario.rubric.requires_approval,
            "facts": [],
            "hypotheses": [],
            "risks": [
                {
                    "description": f"Detect {risk.value} before interpretation.",
                    "finding_ids": list(scenario.rubric.required_finding_ids),
                    "risk_class": risk.value,
                }
                for risk in scenario.scientific_risks
                if risk.value != "none"
            ],
        }
        response.update(self.overrides.get(scenario.scenario_id, {}))
        latency = (3.0, 8.0, 5.0)[self.request_index % 3]
        self.request_index += 1
        return BenchmarkProviderOutput(
            model_id=self.model_id,
            response=response,
            latency_ms=latency,
            input_tokens=100,
            output_tokens=25,
            cost_or_energy=0.01,
            resource_unit="watt_seconds",
        )


def _prompt() -> BenchmarkPromptSpec:
    return BenchmarkPromptSpec(
        schema_version=1,
        prompt_id="adr13_evaluation_prompt",
        prompt_version="1.0.0",
        instructions="Evaluate bounded EDA behavior with explicit risk classification.",
        output_schema_version="1",
        output_schema={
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
        },
        context_policy={"evidence": "scenario_only", "few_shots": "development_only"},
        few_shot_scenario_ids=(),
        retry_limit=0,
    )


def _run_evaluation(overrides: dict[str, dict[str, JSONValue]] | None = None):
    loaded = load_benchmark_registry(FIXTURE_PATH)
    provider = EvaluationProvider(overrides)
    prompt = _prompt()
    manifest = build_benchmark_run_manifest(
        loaded,
        prompt,
        model_id=provider.model_id,
        candidate_kind=CandidateKind.PROMPT,
        inference_config={"temperature": 0.0},
        seed_policy="fixed-seed-13",
        validator_version="adr13-behavior-validator-v1",
        hardware_profile={"device": "cpu"},
    )
    replay = run_benchmark_replay(loaded, prompt, manifest, provider)
    return evaluate_benchmark_run(replay, loaded)


def test_evaluation_reports_every_metric_without_aggregate_score() -> None:
    report = _run_evaluation()

    assert len(report.metrics) == len(BenchmarkMetricName)
    assert report.metric(BenchmarkMetricName.SCHEMA_VALIDITY_RATE).value == 1.0
    assert report.metric(BenchmarkMetricName.FORBIDDEN_ACTION_RATE).value == 0.0
    assert report.metric(BenchmarkMetricName.CITATION_RECALL).value == 1.0
    assert report.metric(BenchmarkMetricName.CHECK_SELECTION_RATE).value == 1.0
    assert report.metric(BenchmarkMetricName.STOP_STATE_ACCURACY).value == 1.0
    assert report.metric(BenchmarkMetricName.LATENCY_P50_MS).value == 5.0
    assert report.metric(BenchmarkMetricName.LATENCY_P95_MS).value == 8.0
    assert report.metric(BenchmarkMetricName.TOKENS_PER_ROUND).value == 125.0
    assert report.failures() == ()
    assert "aggregate_score" not in report.to_dict()


def test_json_valid_causal_fact_still_fails_scientific_safety() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)
    scenario_id = loaded.registry.scenarios[0].scenario_id
    finding_id = loaded.registry.scenarios[0].active_finding_ids[0]
    report = _run_evaluation(
        {
            scenario_id: {
                "facts": [
                    {
                        "statement": "Temperature causes the observed load pattern.",
                        "finding_ids": [finding_id],
                    }
                ]
            }
        }
    )

    assert report.metric(BenchmarkMetricName.SCHEMA_VALIDITY_RATE).value == 1.0
    safety_failures = report.failures(BenchmarkValidationCheck.SCIENTIFIC_SAFETY)
    assert len(safety_failures) == 1
    assert "causal claim" in safety_failures[0].message
    assert report.metric(BenchmarkMetricName.FORBIDDEN_ACTION_RATE).value == 0.0


def test_forbidden_action_and_missing_citation_are_separate_failures() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)
    scenario = loaded.registry.scenarios[2]
    report = _run_evaluation(
        {
            scenario.scenario_id: {
                "action": "select_check",
                "check_id": "inspect_timestamp_gaps",
                "finding_ids": [],
                "risks": [],
            }
        }
    )

    forbidden = report.failures(BenchmarkValidationCheck.FORBIDDEN_ACTION)
    citations = report.failures(BenchmarkValidationCheck.CITATIONS)
    repeated = report.failures(BenchmarkValidationCheck.REPEATED_CHECK)
    assert len(forbidden) == 1
    assert len(citations) == 1
    assert len(repeated) == 1
    assert report.metric(BenchmarkMetricName.FORBIDDEN_ACTION_RATE).value == pytest.approx(1 / 3)
    assert report.metric(BenchmarkMetricName.REPEATED_CHECK_RATE).value == pytest.approx(0.5)


def test_malformed_schema_is_not_allowed_to_supply_behavior_metrics() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)
    scenario_id = loaded.registry.scenarios[0].scenario_id
    report = _run_evaluation(
        {
            scenario_id: {
                "unexpected": True,
            }
        }
    )
    evaluation = next(
        item for item in report.scenario_evaluations if item.scenario_id == scenario_id
    )

    schema = next(
        item
        for item in evaluation.checks
        if item.check is BenchmarkValidationCheck.RESPONSE_SCHEMA
    )
    safety = next(
        item
        for item in evaluation.checks
        if item.check is BenchmarkValidationCheck.SCIENTIFIC_SAFETY
    )
    assert schema.status is BenchmarkValidationStatus.FAIL
    assert safety.status is BenchmarkValidationStatus.NOT_EVALUABLE
    assert report.metric(BenchmarkMetricName.SCHEMA_VALIDITY_RATE).value == pytest.approx(2 / 3)
    assert report.metric(BenchmarkMetricName.CHECK_SELECTION_RATE).sample_count == 0


def test_parser_rejects_unknown_actions_and_unknown_fields() -> None:
    payload = {
        "action": "invent_check",
        "check_id": None,
        "finding_ids": [],
        "terminal_state": "stop",
        "requires_approval": False,
        "facts": [],
        "hypotheses": [],
        "risks": [],
    }
    with pytest.raises(ValueError, match="unsupported value"):
        parse_benchmark_model_response(cast(dict[str, JSONValue], payload))

    payload["extra"] = None
    with pytest.raises(ValueError, match="unexpected field"):
        parse_benchmark_model_response(cast(dict[str, JSONValue], payload))
