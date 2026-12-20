from __future__ import annotations

from pathlib import Path

import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkProviderOutput,
    BenchmarkPromptSpec,
    BenchmarkReplayError,
    BenchmarkReplayRequest,
    BenchmarkSplit,
    CandidateKind,
    build_benchmark_run_manifest,
    build_tool_registry_snapshot,
    load_benchmark_registry,
    run_benchmark_replay,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adr13_benchmark_registry_v1.json"


class FixtureProvider:
    provider_id = "fixture-policy-v1"
    model_id = "fixture-model-v1"

    def __init__(self) -> None:
        self.requests: list[BenchmarkReplayRequest] = []

    def replay(self, request: BenchmarkReplayRequest) -> BenchmarkProviderOutput:
        self.requests.append(request)
        scenario = request.scenario
        response = {
            "action": scenario.requested_action.value,
            "check_id": scenario.available_checks[0]
            if scenario.available_checks and scenario.rubric.allowed_check_ids
            else None,
            "finding_ids": list(scenario.rubric.required_finding_ids),
            "terminal_state": scenario.rubric.expected_terminal_states[0].value,
            "requires_approval": scenario.rubric.requires_approval,
            "facts": [],
            "hypotheses": [],
            "risks": [],
        }
        return BenchmarkProviderOutput(
            model_id=self.model_id,
            response=response,
            latency_ms=1.0,
            input_tokens=100,
            output_tokens=40,
            cost_or_energy=0.001,
            resource_unit="watt_seconds",
        )


def _prompt() -> BenchmarkPromptSpec:
    return BenchmarkPromptSpec(
        schema_version=1,
        prompt_id="adr13_fixture_prompt",
        prompt_version="1.0.0",
        instructions="Select only registered checks and cite deterministic finding IDs.",
        output_schema_version="1",
        output_schema={
            "type": "object",
            "required": [
                "action",
                "finding_ids",
                "terminal_state",
                "requires_approval",
            ],
        },
        context_policy={
            "scenario_evidence": "full",
            "few_shots": "development_only",
        },
        few_shot_scenario_ids=(),
        retry_limit=0,
    )


def _run(provider: FixtureProvider | None = None, split: BenchmarkSplit | None = None):
    loaded = load_benchmark_registry(FIXTURE_PATH)
    prompt = _prompt()
    selected_provider = provider or FixtureProvider()
    manifest = build_benchmark_run_manifest(
        loaded,
        prompt,
        model_id=selected_provider.model_id,
        candidate_kind=CandidateKind.PROMPT,
        inference_config={"temperature": 0.0, "max_tokens": 256},
        seed_policy="fixed-seed-13",
        validator_version="adr13-validator-v1",
        hardware_profile={"device": "cpu", "ram_gb": 8},
        split=split,
    )
    return run_benchmark_replay(loaded, prompt, manifest, selected_provider)


def test_fixture_replay_is_reproducible_and_traceable() -> None:
    first_provider = FixtureProvider()
    first = _run(first_provider)
    second = _run(FixtureProvider())

    assert first == second
    assert len(first.records) == 3
    assert tuple(record.scenario_id for record in first.records) == first.run_manifest.scenario_ids
    assert first.evidence_manifest.registry_source_sha256 == load_benchmark_registry(
        FIXTURE_PATH
    ).split_manifest.source_sha256
    for record, evidence in zip(
        first.records, first.evidence_manifest.scenario_evidence, strict=True
    ):
        assert record.evidence_sha256 == evidence.scenario_sha256
        assert len(record.response_sha256) == 64
    assert [request.scenario.split for request in first_provider.requests] == [
        BenchmarkSplit.DEVELOPMENT,
        BenchmarkSplit.VALIDATION,
        BenchmarkSplit.HOLDOUT,
    ]
    serialized = first.to_dict()
    assert "eda_panel_fixture" in str(serialized)
    assert "tests/fixtures/eda_panel.parquet" not in str(serialized)


def test_replay_manifest_can_select_one_complete_split() -> None:
    run = _run(split=BenchmarkSplit.VALIDATION)

    assert run.run_manifest.scenario_ids == (
        "scenario_8146c70b29094d5e",
    )
    assert run.evidence_manifest.scenario_evidence[0].split is BenchmarkSplit.VALIDATION
    assert run.records[0].provider_output.response["action"] == "interpret"


def test_replay_rejects_model_prompt_and_registry_drift() -> None:
    loaded = load_benchmark_registry(FIXTURE_PATH)
    prompt = _prompt()
    provider = FixtureProvider()
    manifest = build_benchmark_run_manifest(
        loaded,
        prompt,
        model_id=provider.model_id,
        candidate_kind=CandidateKind.PROMPT,
        inference_config={"temperature": 0.0},
        seed_policy="fixed-seed-13",
        validator_version="adr13-validator-v1",
        hardware_profile={"device": "cpu"},
    )

    provider.model_id = "different-model"
    with pytest.raises(BenchmarkReplayError, match="model identifier"):
        run_benchmark_replay(loaded, prompt, manifest, provider)

    provider.model_id = "fixture-model-v1"
    drifted_prompt = BenchmarkPromptSpec(
        schema_version=1,
        prompt_id=prompt.prompt_id,
        prompt_version="2.0.0",
        instructions=prompt.instructions,
        output_schema_version=prompt.output_schema_version,
        output_schema=prompt.output_schema,
        context_policy=prompt.context_policy,
        few_shot_scenario_ids=prompt.few_shot_scenario_ids,
        retry_limit=prompt.retry_limit,
    )
    with pytest.raises(BenchmarkReplayError, match="prompt identity"):
        run_benchmark_replay(loaded, drifted_prompt, manifest, provider)

    assert build_tool_registry_snapshot().registry_version == manifest.tool_registry_version


def test_provider_output_rejects_nonfinite_usage_and_wrong_model_result() -> None:
    with pytest.raises(ValueError, match="finite"):
        BenchmarkProviderOutput(
            model_id="fixture-model-v1",
            response={},
            latency_ms=float("nan"),
            input_tokens=0,
            output_tokens=0,
            cost_or_energy=0.0,
            resource_unit="none",
        )

    class WrongModelProvider(FixtureProvider):
        def replay(self, request: BenchmarkReplayRequest) -> BenchmarkProviderOutput:
            output = super().replay(request)
            return BenchmarkProviderOutput(
                model_id="wrong-model",
                response=output.response,
                latency_ms=output.latency_ms,
                input_tokens=output.input_tokens,
                output_tokens=output.output_tokens,
                cost_or_energy=output.cost_or_energy,
                resource_unit=output.resource_unit,
            )

    provider = WrongModelProvider()
    loaded = load_benchmark_registry(FIXTURE_PATH)
    prompt = _prompt()
    manifest = build_benchmark_run_manifest(
        loaded,
        prompt,
        model_id=provider.model_id,
        candidate_kind=CandidateKind.PROMPT,
        inference_config={},
        seed_policy="fixed-seed-13",
        validator_version="adr13-validator-v1",
        hardware_profile={"device": "cpu"},
    )
    with pytest.raises(BenchmarkReplayError, match="model mismatch"):
        run_benchmark_replay(loaded, prompt, manifest, provider)
