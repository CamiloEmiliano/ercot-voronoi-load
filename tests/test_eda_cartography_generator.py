from dataclasses import replace
import json

import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkPromptSpec,
    build_reference_benchmark_load,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.cartography import (
    CandidateGenerationStatus,
    DeterministicMockGenerator,
    GeneratorDecodingConfig,
    GeneratorError,
    GeneratorIdentity,
    GeneratorProviderOutput,
    PromptRenderFormat,
    ScenarioPromptFormatter,
    build_generator_request,
    compile_benchmark_registry,
    generate_candidate,
    render_decision_prompt,
)

DATASET_VERSION = "adr14_generator_fixture_v1"


def _prompt_spec() -> BenchmarkPromptSpec:
    return BenchmarkPromptSpec(
        schema_version=1,
        prompt_id="adr14_generator_prompt",
        prompt_version="1.0.0",
        instructions="Generate one structured candidate without claiming validation.",
        output_schema_version="agent_response_v1",
        output_schema={
            "type": "object",
            "required": ["action", "finding_ids", "terminal_state"],
        },
        context_policy={"evidence": "bounded_json_only", "few_shots": "none"},
        few_shot_scenario_ids=(),
        retry_limit=0,
    )


def _state_and_prompt(
    *,
    instructions: str | None = None,
    structural_group_id: str = "group_timestamp_gap_refinement",
):
    loaded = build_reference_benchmark_load()
    state = next(
        item
        for item in compile_benchmark_registry(
            loaded,
            _prompt_spec(),
            dataset_version=DATASET_VERSION,
            tool_registry=build_tool_registry_snapshot(),
        )
        if item.structural_group_id == structural_group_id
    )
    formatter = ScenarioPromptFormatter.create(
        formatter_version="adr14_generator_formatter_v1",
        render_format=PromptRenderFormat.JSON_MESSAGES,
        system_instructions=instructions or _prompt_spec().instructions,
    )
    return state, render_decision_prompt(state, formatter)


def _identity() -> GeneratorIdentity:
    return GeneratorIdentity.create(
        provider_id="fixture-provider-v1",
        model_id="fixture-generator-model-v1",
        model_revision="revision-v1",
        prompt_id="adr14_generator_prompt",
        prompt_version="1.0.0",
    )


def _decoding() -> GeneratorDecodingConfig:
    return GeneratorDecodingConfig(
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=256,
        seed=17,
        stop_sequences=("<|im_end|>",),
    )


def _request(*, instructions: str | None = None):
    state, prompt = _state_and_prompt(instructions=instructions)
    return state, build_generator_request(
        state=state,
        rendered_prompt=prompt,
        identity=_identity(),
        decoding=_decoding(),
    )


def test_mock_generator_produces_reproducible_unvalidated_candidate_trace() -> None:
    state, request = _request()
    first = generate_candidate(request, DeterministicMockGenerator(_identity()))
    second = generate_candidate(request, DeterministicMockGenerator(_identity()))

    assert first == second
    assert first.status is CandidateGenerationStatus.UNVALIDATED_CANDIDATE
    assert first.trajectory.request_id == request.request_id
    assert first.trajectory.source_scenario_id == state.source_scenario_id
    assert first.trajectory.structural_group_id == state.structural_group_id
    assert first.trajectory.split is state.split
    assert first.output.model_id == _identity().model_id
    assert first.output.provider_id == _identity().provider_id
    assert first.output.question
    assert first.output.response["action"] == "select_check"
    assert first.output.response["check_id"] == "inspect_timestamp_gaps"
    assert first.output.response["finding_ids"] == list(state.input_state.active_finding_ids)
    assert first.output.response["terminal_state"] == "continue"
    assert first.trajectory.candidate_sha256 == first.candidate_sha256
    assert first.trajectory.provider_output_sha256 == first.output.output_sha256

    payload = json.dumps(first.to_dict(), sort_keys=True)
    assert '"accepted"' not in payload
    assert '"validated"' not in payload
    assert first.trajectory.provider_id == _identity().provider_id
    assert first.trajectory.model_revision == _identity().model_revision
    assert first.trajectory.prompt_sha256 == request.rendered_prompt.prompt_sha256
    assert first.trajectory.decoding_sha256 == _decoding().config_sha256


def test_provider_or_prompt_drift_changes_request_and_candidate_identity() -> None:
    _, first_request = _request()
    _, drifted_prompt_request = _request(instructions="Generate a differently constrained draft.")
    drifted_identity = GeneratorIdentity.create(
        provider_id="fixture-provider-v2",
        model_id="fixture-generator-model-v1",
        model_revision="revision-v2",
        prompt_id="adr14_generator_prompt",
        prompt_version="1.0.1",
    )
    state, prompt = _state_and_prompt()
    drifted_model_request = build_generator_request(
        state=state,
        rendered_prompt=prompt,
        identity=drifted_identity,
        decoding=_decoding(),
    )

    first_candidate = generate_candidate(
        first_request, DeterministicMockGenerator(_identity())
    )
    prompt_candidate = generate_candidate(
        drifted_prompt_request, DeterministicMockGenerator(_identity())
    )
    model_candidate = generate_candidate(
        drifted_model_request,
        DeterministicMockGenerator(drifted_identity),
    )

    assert first_request.request_id != drifted_prompt_request.request_id
    assert first_request.manifest_id != drifted_prompt_request.manifest_id
    assert first_candidate.candidate_id != prompt_candidate.candidate_id
    assert first_request.request_id != drifted_model_request.request_id
    assert first_candidate.candidate_id != model_candidate.candidate_id
    assert first_candidate.trajectory.prompt_sha256 != prompt_candidate.trajectory.prompt_sha256
    assert first_candidate.trajectory.model_revision != model_candidate.trajectory.model_revision


def test_generator_rejects_provider_identity_and_prompt_hash_drift() -> None:
    state, request = _request()
    wrong_provider = DeterministicMockGenerator(
        GeneratorIdentity.create(
            provider_id="different-provider",
            model_id=_identity().model_id,
            model_revision=_identity().model_revision,
            prompt_id=_identity().prompt_id,
            prompt_version=_identity().prompt_version,
        )
    )
    with pytest.raises(GeneratorError, match="provider identity"):
        generate_candidate(request, wrong_provider)

    _, other_prompt = _state_and_prompt(
        structural_group_id="group_load_inventory_overview"
    )
    with pytest.raises(GeneratorError, match="prompt state"):
        build_generator_request(
            state=state,
            rendered_prompt=other_prompt,
            identity=_identity(),
            decoding=replace(
                _decoding(),
                temperature=0.0,
            ),
        )

    with pytest.raises(GeneratorError, match="provider output model"):
        generate_candidate(
            request,
            DriftedOutputGenerator(_identity(), "unexpected-model"),
        )


class DriftedOutputGenerator(DeterministicMockGenerator):
    def __init__(self, identity: GeneratorIdentity, output_model_id: str) -> None:
        super().__init__(identity)
        self.output_model_id = output_model_id

    def generate(self, request):
        output = super().generate(request)
        return GeneratorProviderOutput.create(
            request_id=output.request_id,
            provider_id=output.provider_id,
            model_id=self.output_model_id,
            model_revision=output.model_revision,
            decoding_sha256=output.decoding_sha256,
            question=output.question,
            response=output.response,
            rationale=output.rationale,
            input_tokens=output.input_tokens,
            output_tokens=output.output_tokens,
            latency_ms=output.latency_ms,
        )
