from bayes_demand_fcst.eda.benchmark import (
    BenchmarkPromptSpec,
    build_reference_benchmark_load,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.cartography import (
    CandidateGenerationStatus,
    DeterministicMockGenerator,
    GeneratorDecodingConfig,
    GeneratorIdentity,
    GeneratorProviderOutput,
    PipelineTerminationReason,
    PromptRenderFormat,
    ReleaseStatus,
    ReviewDisposition,
    ReviewFinding,
    ReviewRepairPolicy,
    ReviewRepairReport,
    ReviewRepairStatus,
    ReviewSeverity,
    ReviewerIdentity,
    ReviewerResult,
    ScenarioPromptFormatter,
    build_generator_request,
    compile_benchmark_registry,
    generate_candidate,
    render_decision_prompt,
    validate_candidate_batch,
)

DATASET_VERSION = "adr14_validation_fixture_v1"


def _prompt_spec() -> BenchmarkPromptSpec:
    return BenchmarkPromptSpec(
        schema_version=1,
        prompt_id="adr14_validation_prompt",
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


def _identity(*, provider: str = "fixture-provider-v1", model: str = "fixture-model-v1") -> GeneratorIdentity:
    return GeneratorIdentity.create(
        provider_id=provider,
        model_id=model,
        model_revision="revision-v1",
        prompt_id="adr14_validation_prompt",
        prompt_version="1.0.0",
    )


def _request_and_state(identity: GeneratorIdentity | None = None):
    selected_identity = identity or _identity()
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
        formatter_version="adr14_validation_formatter_v1",
        render_format=PromptRenderFormat.JSON_MESSAGES,
        system_instructions=_prompt_spec().instructions,
    )
    request = build_generator_request(
        state=state,
        rendered_prompt=render_decision_prompt(state, formatter),
        identity=selected_identity,
        decoding=GeneratorDecodingConfig(
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=256,
            seed=29,
            stop_sequences=(),
        ),
    )
    return state, request


def _policy() -> ReviewRepairPolicy:
    return ReviewRepairPolicy.create(
        policy_version="adr14_validation_review_policy_v1",
        max_repair_rounds=1,
        repair_prompt_id="adr14_repair_prompt",
        repair_prompt_version="1.0.0",
    )


def _review_pass(candidate) -> ReviewRepairReport:
    identity = ReviewerIdentity.create(
        provider_id="independent-reviewer-v1",
        model_id="independent-reviewer-model-v1",
        model_revision="1",
        prompt_id="adr14_independent_review",
        prompt_version="1.0.0",
    )
    review = ReviewerResult.create(
        candidate_id=candidate.candidate_id,
        reviewer_identity=identity,
        round_index=0,
        disposition=ReviewDisposition.PASS,
        findings=(),
        rationale="Fixture reviewer pass; deterministic validation remains authoritative.",
    )
    return ReviewRepairReport.create(
        policy=_policy(),
        initial_request_id=candidate.trajectory.request_id,
        initial_candidate_id=candidate.candidate_id,
        final_candidate=candidate,
        reviews=(review,),
        repairs=(),
        status=ReviewRepairStatus.ACCEPTED_FOR_VALIDATION,
        termination_reason=PipelineTerminationReason.REVIEW_PASSED,
    )


def _candidate(provider=None, identity: GeneratorIdentity | None = None):
    selected_identity = identity or (
        provider.identity if provider is not None else _identity()
    )
    state, request = _request_and_state(selected_identity)
    selected_provider = provider or DeterministicMockGenerator(selected_identity)
    candidate = generate_candidate(request, selected_provider)
    return state, request, candidate, _review_pass(candidate)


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


class PrivatePathGenerator(DeterministicMockGenerator):
    def generate(self, request):
        output = super().generate(request)
        response = dict(output.response)
        response["path"] = "/home/private/weather.parquet"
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


def test_validator_accepts_complete_candidate_and_persists_all_checks() -> None:
    _, request, candidate, review = _candidate()

    report = validate_candidate_batch(((request, review),))
    row = report.results[0]

    assert report.accepted_count == 1
    assert report.rejected_count == 0
    assert report.quarantined_count == 0
    assert row.candidate_id == candidate.candidate_id
    assert row.release_status is ReleaseStatus.ACCEPTED
    assert row.passed
    assert {item.check.value for item in row.checks} >= {
        "review_status",
        "response_schema",
        "evidence_facts",
        "citations",
        "registered_checks",
        "permissions",
        "resource_boundary",
        "terminal_state",
        "privacy",
        "duplicate_integrity",
    }


def test_reviewer_pass_cannot_certify_missing_citation_or_private_path() -> None:
    _, request, candidate, review = _candidate(MissingCitationGenerator(_identity()))
    _, private_request, _, private_review = _candidate(PrivatePathGenerator(_identity()))

    report = validate_candidate_batch(
        ((request, review), (private_request, private_review))
    )

    assert report.accepted_count == 0
    assert report.rejected_count == 2
    citation_result = next(item for item in report.results if item.candidate_id == candidate.candidate_id)
    assert not citation_result.passed
    assert any(
        item.check.value == "citations" and not item.passed
        for item in citation_result.checks
    )
    assert any(
        not item.passed and item.check.value == "privacy"
        for result in report.results
        for item in result.checks
    )


def test_exact_duplicate_cannot_enter_release_batch() -> None:
    _, first_request, first_candidate, first_review = _candidate()
    second_identity = _identity(
        provider="fixture-provider-v2",
        model="fixture-model-v2",
    )
    _, second_request, second_candidate, second_review = _candidate(
        DeterministicMockGenerator(second_identity),
        identity=second_identity,
    )

    report = validate_candidate_batch(
        ((first_request, first_review), (second_request, second_review))
    )

    assert first_candidate.candidate_id != second_candidate.candidate_id
    assert report.accepted_count == 0
    assert report.rejected_count == 2
    assert all(
        not result.check_by_name("duplicate_integrity").passed
        for result in report.results
    )


def test_nonaccepted_review_state_is_quarantined_or_rejected() -> None:
    _, request, candidate, _ = _candidate()
    reviewer = ReviewerIdentity.create(
        provider_id="independent-reviewer-v1",
        model_id="independent-reviewer-model-v1",
        model_revision="1",
        prompt_id="adr14_independent_review",
        prompt_version="1.0.0",
    )
    finding = ReviewFinding.create(
        candidate_id=candidate.candidate_id,
        violated_constraint="ambiguous_review",
        relevant_evidence_ids=(),
        severity=ReviewSeverity.WARNING,
        requested_repair="Split the ambiguous case before release.",
    )
    inconclusive = ReviewerResult.create(
        candidate_id=candidate.candidate_id,
        reviewer_identity=reviewer,
        round_index=0,
        disposition=ReviewDisposition.INCONCLUSIVE,
        findings=(finding,),
        rationale="The reviewer cannot resolve the candidate rubric.",
    )
    quarantined_review = ReviewRepairReport.create(
        policy=_policy(),
        initial_request_id=request.request_id,
        initial_candidate_id=candidate.candidate_id,
        final_candidate=candidate,
        reviews=(inconclusive,),
        repairs=(),
        status=ReviewRepairStatus.QUARANTINED,
        termination_reason=PipelineTerminationReason.REVIEWER_INCONCLUSIVE,
    )

    report = validate_candidate_batch(((request, quarantined_review),))
    assert report.accepted_count == 0
    assert report.rejected_count == 0
    assert report.quarantined_count == 1
    assert report.results[0].release_status is ReleaseStatus.QUARANTINED
