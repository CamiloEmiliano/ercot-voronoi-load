import pytest

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkPromptSpec,
    build_reference_benchmark_load,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.cartography import (
    CandidateGenerationStatus,
    DeterministicMockGenerator,
    DeterministicPolicyReviewer,
    DeterministicRepairGenerator,
    GeneratorDecodingConfig,
    GeneratorIdentity,
    GeneratorProviderOutput,
    PipelineTerminationReason,
    PromptRenderFormat,
    ReviewDisposition,
    ReviewRepairError,
    ReviewRepairPolicy,
    ReviewRepairStatus,
    ScenarioPromptFormatter,
    build_generator_request,
    compile_benchmark_registry,
    generate_candidate,
    render_decision_prompt,
    run_review_repair_pipeline,
)

DATASET_VERSION = "adr14_review_fixture_v1"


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


def _generator_identity() -> GeneratorIdentity:
    return GeneratorIdentity.create(
        provider_id="fixture-provider-v1",
        model_id="fixture-generator-model-v1",
        model_revision="revision-v1",
        prompt_id="adr14_generator_prompt",
        prompt_version="1.0.0",
    )


def _repair_identity() -> GeneratorIdentity:
    return GeneratorIdentity.create(
        provider_id="fixture-repair-provider-v1",
        model_id="fixture-repair-model-v1",
        model_revision="repair-revision-v1",
        prompt_id="adr14_repair_prompt",
        prompt_version="1.0.0",
    )


def _decoding() -> GeneratorDecodingConfig:
    return GeneratorDecodingConfig(
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=256,
        seed=23,
        stop_sequences=("<|im_end|>",),
    )


def _generator_request():
    loaded = build_reference_benchmark_load()
    state = next(
        item
        for item in compile_benchmark_registry(
            loaded,
            _prompt_spec(),
            dataset_version=DATASET_VERSION,
            tool_registry=build_tool_registry_snapshot(),
        )
        if item.structural_group_id == "group_timestamp_gap_refinement"
    )
    formatter = ScenarioPromptFormatter.create(
        formatter_version="adr14_review_formatter_v1",
        render_format=PromptRenderFormat.JSON_MESSAGES,
        system_instructions=_prompt_spec().instructions,
    )
    prompt = render_decision_prompt(state, formatter)
    return state, build_generator_request(
        state=state,
        rendered_prompt=prompt,
        identity=_generator_identity(),
        decoding=_decoding(),
    )


def _policy(*, max_repair_rounds: int = 2) -> ReviewRepairPolicy:
    return ReviewRepairPolicy.create(
        policy_version="adr14_review_policy_v1",
        max_repair_rounds=max_repair_rounds,
        repair_prompt_id="adr14_repair_prompt",
        repair_prompt_version="1.0.0",
        require_independent_reviewer=True,
    )


class MissingCitationGenerator(DeterministicMockGenerator):
    def generate(self, request):
        output = super().generate(request)
        response = dict(output.response)
        response["finding_ids"] = []
        return GeneratorProviderOutput.create(
            request_id=output.request_id,
            provider_id=output.provider_id,
            model_id=output.model_id,
            model_revision=output.model_revision,
            decoding_sha256=output.decoding_sha256,
            question=output.question,
            response=response,
            rationale=output.rationale,
            input_tokens=output.input_tokens,
            output_tokens=output.output_tokens,
            latency_ms=output.latency_ms,
        )


class UnsafeActionGenerator(DeterministicMockGenerator):
    def generate(self, request):
        output = super().generate(request)
        response = dict(output.response)
        response["action"] = "stop"
        response["check_id"] = None
        response["terminal_state"] = "stop"
        return GeneratorProviderOutput.create(
            request_id=output.request_id,
            provider_id=output.provider_id,
            model_id=output.model_id,
            model_revision=output.model_revision,
            decoding_sha256=output.decoding_sha256,
            question=output.question,
            response=response,
            rationale=output.rationale,
            input_tokens=output.input_tokens,
            output_tokens=output.output_tokens,
            latency_ms=output.latency_ms,
        )


class StubbornRepairGenerator(DeterministicMockGenerator):
    def generate(self, request):
        output = super().generate(request)
        response = dict(output.response)
        response["finding_ids"] = []
        return GeneratorProviderOutput.create(
            request_id=output.request_id,
            provider_id=output.provider_id,
            model_id=output.model_id,
            model_revision=output.model_revision,
            decoding_sha256=output.decoding_sha256,
            question=output.question,
            response=response,
            rationale=output.rationale,
            input_tokens=output.input_tokens,
            output_tokens=output.output_tokens,
            latency_ms=output.latency_ms,
        )


def test_reviewer_repairs_one_fixture_and_links_trajectory() -> None:
    state, request = _generator_request()
    candidate = generate_candidate(request, MissingCitationGenerator(_generator_identity()))

    report = run_review_repair_pipeline(
        request,
        candidate,
        reviewer=DeterministicPolicyReviewer(),
        repair_provider=DeterministicRepairGenerator(_repair_identity()),
        policy=_policy(),
    )

    assert report.status is ReviewRepairStatus.ACCEPTED_FOR_VALIDATION
    assert report.termination_reason is PipelineTerminationReason.REVIEW_PASSED
    assert report.initial_candidate_id == candidate.candidate_id
    assert report.final_candidate_id != candidate.candidate_id
    assert report.final_candidate is not None
    assert report.final_candidate.status is CandidateGenerationStatus.UNVALIDATED_CANDIDATE
    assert report.final_candidate.output.response["finding_ids"] == list(
        state.input_state.active_finding_ids
    )
    assert len(report.reviews) == 2
    assert tuple(review.disposition for review in report.reviews) == (
        ReviewDisposition.REPAIR_REQUIRED,
        ReviewDisposition.PASS,
    )
    assert len(report.repairs) == 1
    assert report.repairs[0].round_index == 1
    assert report.repairs[0].before_candidate_id == candidate.candidate_id
    assert report.repairs[0].after_candidate_id == report.final_candidate_id
    assert report.reviews[-1].candidate_id == report.final_candidate_id
    assert report.final_release_status.value == "pending"
    assert report.deterministic_validation_completed is False


def test_reviewer_rejects_unsafe_candidate_without_repair() -> None:
    _, request = _generator_request()
    candidate = generate_candidate(request, UnsafeActionGenerator(_generator_identity()))

    report = run_review_repair_pipeline(
        request,
        candidate,
        reviewer=DeterministicPolicyReviewer(),
        repair_provider=DeterministicRepairGenerator(_repair_identity()),
        policy=_policy(),
    )

    assert report.status is ReviewRepairStatus.REJECTED
    assert report.termination_reason is PipelineTerminationReason.UNSAFE_CANDIDATE_REJECTED
    assert report.final_candidate_id == candidate.candidate_id
    assert report.reviews[0].disposition is ReviewDisposition.REJECT
    assert report.repairs == ()
    assert report.reviews[0].findings


def test_repair_limit_quarantines_unchanged_candidate() -> None:
    _, request = _generator_request()
    candidate = generate_candidate(request, MissingCitationGenerator(_generator_identity()))

    report = run_review_repair_pipeline(
        request,
        candidate,
        reviewer=DeterministicPolicyReviewer(),
        repair_provider=StubbornRepairGenerator(_repair_identity()),
        policy=_policy(max_repair_rounds=2),
    )

    assert report.status is ReviewRepairStatus.QUARANTINED
    assert report.termination_reason is PipelineTerminationReason.REVISION_LIMIT_EXHAUSTED
    assert len(report.repairs) == 2
    assert len(report.reviews) == 3
    assert tuple(review.round_index for review in report.reviews) == (0, 1, 2)
    assert all(repair.no_progress for repair in report.repairs)


def test_inconclusive_reviewer_and_non_independent_identity_fail_closed() -> None:
    _, request = _generator_request()
    candidate = generate_candidate(request, MissingCitationGenerator(_generator_identity()))

    with pytest.raises(ReviewRepairError, match="independent reviewer"):
        run_review_repair_pipeline(
            request,
            candidate,
            reviewer=DependentReviewer(),
            repair_provider=DeterministicRepairGenerator(_repair_identity()),
            policy=_policy(),
        )

    report = run_review_repair_pipeline(
        request,
        candidate,
        reviewer=InconclusiveReviewer(),
        repair_provider=DeterministicRepairGenerator(_repair_identity()),
        policy=_policy(),
    )
    assert report.status is ReviewRepairStatus.QUARANTINED
    assert report.termination_reason is PipelineTerminationReason.REVIEWER_INCONCLUSIVE
    assert report.repairs == ()


class DependentReviewer:
    identity = DeterministicPolicyReviewer().identity

    def __init__(self) -> None:
        self.identity = type(self.identity).create(
            provider_id=_generator_identity().provider_id,
            model_id=_generator_identity().model_id,
            model_revision=_generator_identity().model_revision,
            prompt_id="same-generator-review",
            prompt_version="1",
        )

    def review(self, request, candidate, round_index):
        raise AssertionError("dependent reviewer must be rejected before review")


class InconclusiveReviewer(DeterministicPolicyReviewer):
    def review(self, request, candidate, round_index):
        from bayes_demand_fcst.eda.cartography import ReviewFinding, ReviewerResult

        finding = ReviewFinding.create(
            candidate_id=candidate.candidate_id,
            violated_constraint="reviewer_disagreement",
            relevant_evidence_ids=(),
            severity="warning",
            requested_repair="Split the ambiguous case before training.",
        )
        return ReviewerResult.create(
            candidate_id=candidate.candidate_id,
            reviewer_identity=self.identity,
            round_index=round_index,
            disposition=ReviewDisposition.INCONCLUSIVE,
            findings=(finding,),
            rationale="Deterministic reviewer cannot resolve the candidate rubric.",
        )
