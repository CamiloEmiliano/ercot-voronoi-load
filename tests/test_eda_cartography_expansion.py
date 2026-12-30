import pytest

from bayes_demand_fcst.eda.benchmark import (
    ArtifactMode,
    BenchmarkPromptSpec,
    BenchmarkSplit,
    DifficultyBand,
    EvidenceState,
    ScientificRisk,
    SessionState,
    build_reference_benchmark_load,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.cartography import (
    ExpansionCoverageStatus,
    ExpansionRole,
    SyntheticExpansionPolicy,
    SyntheticRegionRequest,
    expand_synthetic_scenarios,
)

DATASET_VERSION = "adr14_expansion_fixture_v1"
COMPILER_VERSION = "adr14_decision_compiler_v1"


def _prompt_spec() -> BenchmarkPromptSpec:
    return BenchmarkPromptSpec(
        schema_version=1,
        prompt_id="adr14_expansion_prompt",
        prompt_version="1.0.0",
        instructions="Use only deterministic evidence and registered read-only checks.",
        output_schema_version="agent_response_v1",
        output_schema={
            "type": "object",
            "required": ["action", "finding_ids", "terminal_state"],
        },
        context_policy={"evidence": "bounded_json_only", "few_shots": "none"},
        few_shot_scenario_ids=(),
        retry_limit=0,
    )


def _policy() -> SyntheticExpansionPolicy:
    return SyntheticExpansionPolicy.create(
        policy_version="adr14_expansion_policy_v1",
        max_total_variants=12,
        max_triads_per_region=1,
    )


def _development_request(*, triad_count: int = 1) -> SyntheticRegionRequest:
    loaded = build_reference_benchmark_load()
    scenario = next(
        item
        for item in loaded.registry.scenarios
        if item.structural_group_id == "group_timestamp_gap_refinement"
    )
    return SyntheticRegionRequest.create(
        source_scenario_id=scenario.scenario_id,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.CONTRADICTORY,
        session_state=SessionState.NEAR_BUDGET,
        scientific_risk=ScientificRisk.PROVENANCE_GAP,
        difficulty_band=DifficultyBand.HARD,
        triad_count=triad_count,
    )


def test_synthetic_expansion_is_deterministic_split_safe_and_structurally_labeled() -> None:
    loaded = build_reference_benchmark_load()
    request = _development_request()

    first = expand_synthetic_scenarios(
        loaded,
        _prompt_spec(),
        requests=(request,),
        policy=_policy(),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )
    second = expand_synthetic_scenarios(
        loaded,
        _prompt_spec(),
        requests=(request,),
        policy=_policy(),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )

    assert first == second
    assert first.accepted_variant_count == 3
    assert first.accepted_triad_count == 1
    assert first.rejected_region_count == 0
    assert first.uncovered_region_count == 0
    assert {item.role for item in first.variants} == set(ExpansionRole)
    assert len({item.compiled_state.state_sha256 for item in first.variants}) == 3

    source = next(
        item
        for item in loaded.registry.scenarios
        if item.scenario_id == request.source_scenario_id
    )
    for variant in first.variants:
        assert variant.source_scenario_id == source.scenario_id
        assert variant.structural_group_id == source.structural_group_id
        assert variant.split is BenchmarkSplit.DEVELOPMENT
        assert variant.split is source.split
        assert variant.compiled_state.taxonomy.artifact_mode is request.artifact_mode
        assert variant.compiled_state.taxonomy.evidence_state is request.evidence_state
        assert variant.compiled_state.taxonomy.session_state is request.session_state
        assert (
            variant.compiled_state.taxonomy.scientific_risk
            is request.scientific_risk
        )
        assert variant.compiled_state.taxonomy.difficulty_band is request.difficulty_band
        assert variant.compiled_state.scientific_risks == (request.scientific_risk,)
        assert variant.compiled_state.mutation is not None

    coverage = first.coverage[0]
    assert coverage.status is ExpansionCoverageStatus.ACCEPTED
    assert coverage.accepted_triad_count == 1
    assert coverage.generated_variant_ids == tuple(
        item.variant_id for item in first.variants
    )


def test_expansion_reports_rejected_and_uncovered_regions_without_expanding_them() -> None:
    loaded = build_reference_benchmark_load()
    validation_source = next(
        item for item in loaded.registry.scenarios if item.split is BenchmarkSplit.VALIDATION
    )
    holdout_source = next(
        item for item in loaded.registry.scenarios if item.split is BenchmarkSplit.HOLDOUT
    )

    validation_request = SyntheticRegionRequest.create(
        source_scenario_id=validation_source.scenario_id,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.SPARSE,
        session_state=SessionState.FIRST_ROUND,
        scientific_risk=ScientificRisk.PROVENANCE_GAP,
        difficulty_band=DifficultyBand.AMBIGUOUS,
    )
    holdout_request = SyntheticRegionRequest.create(
        source_scenario_id=holdout_source.scenario_id,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.SPARSE,
        session_state=SessionState.FIRST_ROUND,
        scientific_risk=ScientificRisk.PROVENANCE_GAP,
        difficulty_band=DifficultyBand.HARD,
    )
    missing_request = SyntheticRegionRequest.create(
        source_scenario_id="scenario_ffffffffffffffff",
        artifact_mode=ArtifactMode.UNAVAILABLE,
        evidence_state=EvidenceState.UNAVAILABLE,
        session_state=SessionState.NOT_APPLICABLE,
        scientific_risk=ScientificRisk.PROVENANCE_GAP,
        difficulty_band=DifficultyBand.NEW,
    )
    quota_request = _development_request(triad_count=2)

    report = expand_synthetic_scenarios(
        loaded,
        _prompt_spec(),
        requests=(
            validation_request,
            holdout_request,
            missing_request,
            quota_request,
        ),
        policy=_policy(),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )

    assert report.accepted_variant_count == 0
    assert report.accepted_triad_count == 0
    assert report.rejected_region_count == 3
    assert report.uncovered_region_count == 1
    statuses = {
        item.region_id: item.status for item in report.coverage
    }
    reasons = {
        item.region_id: item.reason for item in report.coverage
    }
    assert statuses[validation_request.region_id] is ExpansionCoverageStatus.REJECTED
    assert statuses[holdout_request.region_id] is ExpansionCoverageStatus.REJECTED
    assert statuses[quota_request.region_id] is ExpansionCoverageStatus.REJECTED
    assert statuses[missing_request.region_id] is ExpansionCoverageStatus.UNCOVERED
    assert all(item.generated_variant_ids == () for item in report.coverage)
    assert "development" in reasons[validation_request.region_id]
    assert "triads_per_region" in reasons[quota_request.region_id]
    assert "source scenario" in reasons[missing_request.region_id]


def test_expansion_policy_enforces_total_variant_and_region_uniqueness() -> None:
    loaded = build_reference_benchmark_load()
    request = _development_request()

    with pytest.raises(ValueError, match="development only"):
        SyntheticExpansionPolicy.create(
            policy_version="unsafe_expansion_policy_v1",
            max_total_variants=3,
            max_triads_per_region=1,
            allowed_splits=(BenchmarkSplit.HOLDOUT,),
        )

    with pytest.raises(ValueError, match="duplicate region"):
        expand_synthetic_scenarios(
            loaded,
            _prompt_spec(),
            requests=(request, request),
            policy=_policy(),
            dataset_version=DATASET_VERSION,
            compiler_version=COMPILER_VERSION,
            tool_registry=build_tool_registry_snapshot(),
        )

    report = expand_synthetic_scenarios(
        loaded,
        _prompt_spec(),
        requests=(request,),
        policy=SyntheticExpansionPolicy.create(
            policy_version="small_expansion_policy_v1",
            max_total_variants=2,
            max_triads_per_region=1,
        ),
        dataset_version=DATASET_VERSION,
        compiler_version=COMPILER_VERSION,
        tool_registry=build_tool_registry_snapshot(),
    )

    assert report.accepted_variant_count == 0
    assert report.coverage[0].status is ExpansionCoverageStatus.REJECTED
    assert "max_total_variants" in report.coverage[0].reason
