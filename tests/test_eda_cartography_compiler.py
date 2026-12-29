import hashlib
import json

import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkPromptSpec,
    BenchmarkSplit,
    BenchmarkToolRegistrySnapshot,
    build_reference_benchmark_load,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.cartography import (
    PromptRenderFormat,
    ScenarioCompilationError,
    ScenarioMutation,
    ScenarioPromptFormatter,
    compile_benchmark_registry,
    compile_benchmark_scenario,
    render_decision_prompt,
)

DATASET_VERSION = "adr14_compiler_fixture_v1"
COMPILER_VERSION = "adr14_decision_compiler_v1"


def _prompt_spec() -> BenchmarkPromptSpec:
    return BenchmarkPromptSpec(
        schema_version=1,
        prompt_id="adr14_compiler_prompt",
        prompt_version="1.0.0",
        instructions="Use only deterministic evidence and registered read-only checks.",
        output_schema_version="agent_response_v1",
        output_schema={
            "type": "object",
            "required": ["action", "finding_ids", "terminal_state"],
            "properties": {
                "action": {"type": "string"},
                "finding_ids": {"type": "array"},
                "terminal_state": {"type": "string"},
            },
        },
        context_policy={
            "evidence": "bounded_json_only",
            "few_shots": "development_only",
            "paths": "forbidden",
        },
        few_shot_scenario_ids=(),
        retry_limit=0,
    )


def _json_formatter() -> ScenarioPromptFormatter:
    return ScenarioPromptFormatter.create(
        formatter_version="adr14_prompt_formatter_v1",
        render_format=PromptRenderFormat.JSON_MESSAGES,
        system_instructions=_prompt_spec().instructions,
    )


def _chatml_formatter() -> ScenarioPromptFormatter:
    return ScenarioPromptFormatter.create(
        formatter_version="adr14_prompt_formatter_v1",
        render_format=PromptRenderFormat.CHATML,
        system_instructions=_prompt_spec().instructions,
    )


def test_reference_registry_compiles_deterministically_with_bounded_context() -> None:
    loaded = build_reference_benchmark_load()

    first = compile_benchmark_registry(
        loaded,
        _prompt_spec(),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )
    second = compile_benchmark_registry(
        loaded,
        _prompt_spec(),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )

    assert first == second
    assert len(first) == 12
    assert {item.split for item in first} == set(BenchmarkSplit)
    assert {item.source_scenario_id for item in first} == set(
        loaded.registry.scenario_ids()
    )

    timestamp = next(
        item
        for item in first
        if item.structural_group_id == "group_timestamp_gap_refinement"
    )
    assert timestamp.input_state.active_finding_ids
    assert "inspect_timestamp_gaps" in timestamp.input_state.check_registry[
        "available_checks"
    ]
    assert timestamp.input_state.check_registry["registry_version"].startswith(
        "eda_tool_registry_"
    )
    assert timestamp.input_state.authorization["allowed_check_ids"] == [
        "inspect_timestamp_gaps"
    ]
    assert timestamp.input_state.output_schema_version == "agent_response_v1"
    assert timestamp.output_schema == _prompt_spec().output_schema
    serialized = json.dumps(timestamp.to_dict(), sort_keys=True)
    assert "tests/fixtures/eda_panel.parquet" not in serialized
    assert "raw_rows" not in serialized


def test_same_state_renders_stably_for_multiple_chat_formats() -> None:
    loaded = build_reference_benchmark_load()
    compiled = compile_benchmark_registry(
        loaded,
        _prompt_spec(),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )
    state = compiled[0]

    json_prompt = render_decision_prompt(state, _json_formatter())
    repeated = render_decision_prompt(state, _json_formatter())
    chatml_prompt = render_decision_prompt(state, _chatml_formatter())

    assert json_prompt == repeated
    assert json_prompt.state_sha256 == state.state_sha256
    assert json_prompt.prompt_sha256 != chatml_prompt.prompt_sha256
    assert json_prompt.rendered_text == json.dumps(
        json.loads(json_prompt.rendered_text),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    assert chatml_prompt.rendered_text.startswith("<|im_start|>system\n")
    assert "tests/fixtures/eda_panel.parquet" not in json_prompt.rendered_text

    user_payload = json.loads(json_prompt.messages[-1]["content"])
    assert user_payload["active_finding_ids"] == list(
        state.input_state.active_finding_ids
    )
    assert user_payload["available_checks"] == state.input_state.check_registry[
        "available_checks"
    ]
    assert user_payload["authorization"] == state.input_state.authorization
    assert user_payload["output_schema"] == state.output_schema


def test_deterministic_mutation_recomputes_finding_without_changing_lineage() -> None:
    loaded = build_reference_benchmark_load()
    scenario = next(
        item
        for item in loaded.registry.scenarios
        if item.structural_group_id == "group_timestamp_gap_refinement"
    )
    mutation = ScenarioMutation.create(
        source_scenario_id=scenario.scenario_id,
        mutation_version="counterfactual_gap_v1",
        question_override="Inspect the same registered timestamp check with one more gap.",
        evidence_updates={"gap_status": "known"},
        session_history_append=(
            {"round": 1, "action": "request_registered_check"},
        ),
        budget_updates={"remaining_rounds": 2},
    )

    source = compile_benchmark_scenario(
        scenario,
        _prompt_spec(),
        benchmark_version=loaded.registry.benchmark_version,
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )
    mutated = compile_benchmark_scenario(
        scenario,
        _prompt_spec(),
        benchmark_version=loaded.registry.benchmark_version,
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
        mutation=mutation,
    )

    assert mutated.source_scenario_id == source.source_scenario_id
    assert mutated.structural_group_id == source.structural_group_id
    assert mutated.split is source.split
    assert mutated.state_sha256 != source.state_sha256
    assert mutated.input_state.question == mutation.question_override
    assert mutated.input_state.active_finding_ids != source.input_state.active_finding_ids
    assert mutated.input_state.deterministic_evidence_bundle["evidence"] == {
        "duplicate_count": 0,
        "gap_status": "known",
    }
    assert source.input_state.deterministic_evidence_bundle["evidence"] == {
        "duplicate_count": 0,
        "gap_status": "unknown",
    }
    assert len(mutated.input_state.session_history_summary["history"]) == 1
    assert mutated.input_state.budgets["remaining_rounds"] == 2
    assert mutated.mutation == mutation


def test_compiler_rejects_wrong_mutation_source_and_unregistered_check_context() -> None:
    loaded = build_reference_benchmark_load()
    scenario = loaded.registry.scenarios[0]
    wrong_mutation = ScenarioMutation.create(
        source_scenario_id="scenario_0000000000000001",
        mutation_version="wrong_source_v1",
        question_override="Use the same evidence.",
    )

    with pytest.raises(ScenarioCompilationError, match="source scenario"):
        compile_benchmark_scenario(
            scenario,
            _prompt_spec(),
            benchmark_version=loaded.registry.benchmark_version,
            dataset_version=DATASET_VERSION,
            compiler_version=COMPILER_VERSION,
            tool_registry=build_tool_registry_snapshot(),
            mutation=wrong_mutation,
        )

    tool_registry = build_tool_registry_snapshot()
    checks = tuple(
        check
        for check in tool_registry.checks
        if check["check_id"] != "summarize_load_by_hour"
    )
    registry_sha256 = hashlib.sha256(
        json.dumps(
            {"checks": list(checks)},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    drifted_registry = BenchmarkToolRegistrySnapshot(
        schema_version=tool_registry.schema_version,
        registry_version=f"eda_tool_registry_{registry_sha256[:16]}",
        registry_sha256=registry_sha256,
        checks=checks,
    )
    with pytest.raises(ScenarioCompilationError, match="registered check"):
        compile_benchmark_scenario(
            loaded.registry.scenarios[9],
            _prompt_spec(),
            benchmark_version=loaded.registry.benchmark_version,
            dataset_version=DATASET_VERSION,
            compiler_version=COMPILER_VERSION,
            tool_registry=drifted_registry,
        )
