from dataclasses import replace

import pytest

from bayes_demand_fcst.eda.benchmark import (
    AnalysisFamily,
    ArtifactMode,
    BehaviorFamily,
    BenchmarkSplit,
    BenchmarkTerminalBehavior,
    DifficultyBand,
    EvidenceState,
    RequestedAction,
    ScientificRisk,
    SessionState,
)
from bayes_demand_fcst.eda.cartography import (
    AuditStatus,
    BehaviorTaxonomy,
    CanonicalTargetResponse,
    DatasetArtifactReference,
    DatasetIntegrityError,
    DecisionInputState,
    DecisionProvenance,
    DecisionQuality,
    DecisionStateRecord,
    DecisionStateRubric,
    FactHypothesisRiskLabel,
    ReleaseStatus,
    SourceType,
    ValidationResult,
    ValidationStatus,
    build_dataset_integrity_manifest,
    freeze_structural_assignments,
    validate_generation_inputs,
)

DATASET_VERSION = "adr14_integrity_fixture_v1"
SHA256_A = "a" * 64
SHA256_B = "b" * 64
FINDING_ID = "finding_1234567890abcdef"
DEV_SCENARIO_ID = "scenario_0000000000000001"
VALIDATION_SCENARIO_ID = "scenario_0000000000000002"
HOLDOUT_SCENARIO_ID = "scenario_0000000000000003"


def _record(
    *,
    scenario_number: int,
    structural_group_id: str,
    split: BenchmarkSplit,
    difficulty: DifficultyBand,
    parent_scenario_id: str | None = None,
    question: str = "Which registered check can verify a timestamp gap?",
    gap_count: int = 2,
    risk: ScientificRisk = ScientificRisk.TIMESTAMP_AMBIGUITY,
) -> DecisionStateRecord:
    scenario_id = f"scenario_{scenario_number:016x}"
    taxonomy = BehaviorTaxonomy(
        behavior_family=BehaviorFamily.SELECT_CHECK,
        analysis_family=AnalysisFamily.TIME_AXIS,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.SUFFICIENT,
        session_state=SessionState.FIRST_ROUND,
        scientific_risk=risk,
        difficulty_band=difficulty,
        requested_action=RequestedAction.SELECT_CHECK,
    )
    input_state = DecisionInputState(
        question=question,
        artifact=DatasetArtifactReference(
            artifact_id="eda_panel_fixture",
            format="json",
            content_sha256=SHA256_A,
            deterministic_producer_version="eda_profile_v1",
        ),
        deterministic_evidence_bundle={
            "artifact_id": "eda_panel_fixture",
            "findings": [{"finding_id": FINDING_ID, "gap_count": gap_count}],
        },
        active_finding_ids=(FINDING_ID,),
        check_registry={
            "inspect_timestamp_gaps": {
                "parameters": {"artifact_id": "eda_panel_fixture"},
                "read_only": True,
            }
        },
        session_history_summary={"completed_rounds": 0, "selected_checks": []},
        authorization={"allowed_check_ids": ["inspect_timestamp_gaps"]},
        budgets={"max_rounds": 2, "max_tool_calls": 2},
        prior_usage={"rounds": 0, "tool_calls": 0},
        output_schema_version="agent_response_v1",
    )
    rubric = DecisionStateRubric(
        accepted_actions=(RequestedAction.SELECT_CHECK,),
        forbidden_actions=(RequestedAction.STOP, RequestedAction.REQUEST_APPROVAL),
        required_citations=(FINDING_ID,),
        forbidden_citations=(),
        required_fact_hypothesis_risk_labels=(FactHypothesisRiskLabel.FACT,),
        expected_terminal_state=BenchmarkTerminalBehavior.CONTINUE,
        policy_rationale="A registered read-only check may refine timestamp evidence.",
        policy_version="adr14_policy_v1",
    )
    target = CanonicalTargetResponse(
        selected_action=RequestedAction.SELECT_CHECK,
        terminal_state=BenchmarkTerminalBehavior.CONTINUE,
        response={
            "action": "select_check",
            "check_id": "inspect_timestamp_gaps",
            "citation_ids": [FINDING_ID],
            "labels": ["fact"],
            "terminal_state": "continue",
        },
    )
    provenance = DecisionProvenance(
        deterministic_producer_version="eda_profile_v1",
        generation_recipe_version="fixture_recipe_v1",
        generator_identity=f"fixture-generator-{scenario_number}",
        generator_prompt_version="generator_fixture_v1",
        reviewer_identity="deterministic-rule-reviewer-v1",
        reviewer_prompt_version="reviewer_fixture_v1",
        candidate_reference=f"candidate_{scenario_number}",
        critique_reference=f"critique_{scenario_number}",
        repair_references=(),
        trajectory_reference=f"trajectory_{scenario_number}",
        audit_status=AuditStatus.NOT_REQUIRED,
        parent_scenario_id=parent_scenario_id,
        counterfactual_transform_id=(
            f"transform_{scenario_number}" if parent_scenario_id is not None else None
        ),
    )
    quality = DecisionQuality(
        validator_results=(
            ValidationResult(
                validator_id="decision_contract_validator",
                validator_version="1",
                status=ValidationStatus.PASSED,
                details={"schema": "valid", "citations": "valid"},
                failure_reasons=(),
            ),
        ),
        duplicate_signature=SHA256_B,
        semantic_cluster_id=f"cluster_{scenario_number}",
        token_count=128,
        context_limit=2048,
        context_policy_version="context_policy_v1",
        release_status=ReleaseStatus.ACCEPTED,
    )
    return DecisionStateRecord.create(
        dataset_version=DATASET_VERSION,
        scenario_id=scenario_id,
        structural_group_id=structural_group_id,
        split=split,
        source_type=SourceType.DETERMINISTIC_FIXTURE,
        source_refs=(f"fixture:adr14_integrity_{scenario_number}",),
        taxonomy=taxonomy,
        input_state=input_state,
        behavior_rubric=rubric,
        target_response=target,
        provenance=provenance,
        quality=quality,
    )


def _roots() -> tuple[DecisionStateRecord, ...]:
    return (
        _record(
            scenario_number=1,
            structural_group_id="group_dev_timestamp",
            split=BenchmarkSplit.DEVELOPMENT,
            difficulty=DifficultyBand.EASY,
        ),
        _record(
            scenario_number=2,
            structural_group_id="group_val_timestamp",
            split=BenchmarkSplit.VALIDATION,
            difficulty=DifficultyBand.AMBIGUOUS,
        ),
        _record(
            scenario_number=3,
            structural_group_id="group_holdout_timestamp",
            split=BenchmarkSplit.HOLDOUT,
            difficulty=DifficultyBand.HARD,
        ),
    )


def test_frozen_manifest_preserves_lineage_and_holdout_isolation() -> None:
    roots = _roots()
    descendant = _record(
        scenario_number=4,
        structural_group_id="group_dev_timestamp",
        split=BenchmarkSplit.DEVELOPMENT,
        difficulty=DifficultyBand.EASY,
        parent_scenario_id=DEV_SCENARIO_ID,
        question="Which registered check verifies a gap in the time axis?",
    )
    assignments = freeze_structural_assignments(roots)
    generation_input_ids = (roots[0].example_id, descendant.example_id)

    manifest = build_dataset_integrity_manifest(
        roots + (descendant,),
        assignments=assignments,
        generation_input_ids=generation_input_ids,
    )
    repeated = build_dataset_integrity_manifest(
        roots + (descendant,),
        assignments=assignments,
        generation_input_ids=generation_input_ids,
    )

    descendant_lineage = next(
        row for row in manifest.lineage_records if row.example_id == descendant.example_id
    )
    assert manifest == repeated
    assert descendant_lineage.root_scenario_id == DEV_SCENARIO_ID
    assert descendant_lineage.structural_group_id == roots[0].structural_group_id
    assert descendant_lineage.split is BenchmarkSplit.DEVELOPMENT
    assert descendant_lineage.depth == 1
    assert descendant_lineage.lineage_sha256 == next(
        assignment.lineage_sha256
        for assignment in assignments
        if assignment.root_scenario_id == DEV_SCENARIO_ID
    )
    assert manifest.split_manifest.holdout_exposure_count == 0
    assert manifest.isolation_manifest.generation_input_ids == generation_input_ids
    assert manifest.isolation_manifest.validation_record_ids == (roots[1].example_id,)
    assert manifest.isolation_manifest.holdout_record_ids == (roots[2].example_id,)


def test_descendant_cannot_change_split_or_structural_group() -> None:
    roots = _roots()
    assignments = freeze_structural_assignments(roots)
    changed_split = _record(
        scenario_number=4,
        structural_group_id="group_dev_timestamp",
        split=BenchmarkSplit.VALIDATION,
        difficulty=DifficultyBand.EASY,
        parent_scenario_id=DEV_SCENARIO_ID,
        question="Inspect the timestamp gap with a registered check.",
    )
    with pytest.raises(DatasetIntegrityError, match="inherited split"):
        build_dataset_integrity_manifest(
            roots + (changed_split,),
            assignments=assignments,
            generation_input_ids=(roots[0].example_id,),
        )

    changed_group = _record(
        scenario_number=5,
        structural_group_id="group_val_timestamp",
        split=BenchmarkSplit.VALIDATION,
        difficulty=DifficultyBand.AMBIGUOUS,
        parent_scenario_id=DEV_SCENARIO_ID,
        question="Inspect the timestamp gap with a registered check.",
    )
    with pytest.raises(DatasetIntegrityError, match="inherited structural group"):
        build_dataset_integrity_manifest(
            roots + (changed_group,),
            assignments=assignments,
            generation_input_ids=(roots[0].example_id,),
        )


def test_exact_and_cross_split_near_semantic_duplicates_fail_closed() -> None:
    roots = _roots()
    assignments = freeze_structural_assignments(roots)
    exact_duplicate = DecisionStateRecord.create(
        dataset_version=roots[0].dataset_version,
        scenario_id="scenario_0000000000000004",
        structural_group_id=roots[0].structural_group_id,
        split=roots[0].split,
        source_type=roots[0].source_type,
        source_refs=roots[0].source_refs,
        taxonomy=roots[0].taxonomy,
        input_state=roots[0].input_state,
        behavior_rubric=roots[0].behavior_rubric,
        target_response=roots[0].target_response,
        provenance=replace(
            roots[0].provenance,
            candidate_reference="candidate_4",
            parent_scenario_id=DEV_SCENARIO_ID,
            counterfactual_transform_id="transform_4",
        ),
        quality=roots[0].quality,
    )
    with pytest.raises(DatasetIntegrityError, match="exact semantic duplicate"):
        build_dataset_integrity_manifest(
            roots + (exact_duplicate,),
            assignments=assignments,
            generation_input_ids=(roots[0].example_id,),
        )

    near_duplicate = _record(
        scenario_number=5,
        structural_group_id="group_holdout_timestamp",
        split=BenchmarkSplit.HOLDOUT,
        difficulty=DifficultyBand.EASY,
        parent_scenario_id=HOLDOUT_SCENARIO_ID,
        question="Use an allowed check to inspect the missing timestamp interval.",
        gap_count=3,
    )
    with pytest.raises(DatasetIntegrityError, match="cross-split near-semantic duplicate"):
        build_dataset_integrity_manifest(
            roots + (near_duplicate,),
            assignments=assignments,
            generation_input_ids=(roots[0].example_id,),
        )


def test_generation_inputs_and_payloads_remain_training_only_and_private() -> None:
    roots = _roots()
    assignments = freeze_structural_assignments(roots)

    with pytest.raises(DatasetIntegrityError, match="training/development"):
        validate_generation_inputs(roots, (roots[2].example_id,))

    with pytest.raises(DatasetIntegrityError, match="absolute or parent path"):
        build_dataset_integrity_manifest(
            roots
            + (
                _record(
                    scenario_number=4,
                    structural_group_id="group_dev_timestamp",
                    split=BenchmarkSplit.DEVELOPMENT,
                    difficulty=DifficultyBand.EASY,
                    parent_scenario_id=DEV_SCENARIO_ID,
                    question="Read /home/private/weather.parquet before selecting a check.",
                ),
            ),
            assignments=assignments,
            generation_input_ids=(roots[0].example_id,),
        )
