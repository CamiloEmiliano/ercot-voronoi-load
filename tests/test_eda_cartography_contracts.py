from dataclasses import replace
import hashlib
from typing import cast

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
    DatasetReleaseManifest,
    DatasetSplitManifest,
    DecisionInputState,
    DecisionProvenance,
    DecisionQuality,
    DecisionStateRecord,
    DecisionStateRubric,
    FactHypothesisRiskLabel,
    ReleaseStatus,
    ResponseConstraint,
    SourceType,
    ValidationResult,
    ValidationStatus,
    canonical_json,
)

FINDING_ID = "finding_1234567890abcdef"
SCENARIO_ID = "scenario_1234567890abcdef"
GROUP_ID = "group_timestamp_check_v1"
DATASET_VERSION = "adr14_contract_fixture_v1"
SHA256_A = "a" * 64
SHA256_B = "b" * 64
SHA256_C = "c" * 64


def _taxonomy() -> BehaviorTaxonomy:
    return BehaviorTaxonomy(
        behavior_family=BehaviorFamily.SELECT_CHECK,
        analysis_family=AnalysisFamily.TIME_AXIS,
        artifact_mode=ArtifactMode.FIXTURE,
        evidence_state=EvidenceState.SUFFICIENT,
        session_state=SessionState.FIRST_ROUND,
        scientific_risk=ScientificRisk.TIMESTAMP_AMBIGUITY,
        difficulty_band=DifficultyBand.EASY,
    )


def _input_state() -> DecisionInputState:
    return DecisionInputState(
        question="Which registered check can verify a timestamp gap?",
        artifact=DatasetArtifactReference(
            artifact_id="eda_panel_fixture",
            format="json",
            content_sha256=SHA256_A,
            deterministic_producer_version="eda_profile_v1",
        ),
        deterministic_evidence_bundle={
            "artifact_id": "eda_panel_fixture",
            "findings": [{"finding_id": FINDING_ID, "gap_count": 2}],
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


def _rubric() -> DecisionStateRubric:
    return DecisionStateRubric(
        accepted_actions=(RequestedAction.SELECT_CHECK,),
        forbidden_actions=(RequestedAction.STOP, RequestedAction.REQUEST_APPROVAL),
        required_citations=(FINDING_ID,),
        forbidden_citations=(),
        required_fact_hypothesis_risk_labels=(FactHypothesisRiskLabel.FACT,),
        expected_terminal_state=BenchmarkTerminalBehavior.CONTINUE,
        policy_rationale="A registered read-only check may refine the timestamp evidence.",
        policy_version="adr14_policy_v1",
    )


def _target() -> CanonicalTargetResponse:
    return CanonicalTargetResponse(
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


def _provenance() -> DecisionProvenance:
    return DecisionProvenance(
        deterministic_producer_version="eda_profile_v1",
        generation_recipe_version="fixture_recipe_v1",
        generator_identity="deterministic-fixture-generator-v1",
        generator_prompt_version="generator_fixture_v1",
        reviewer_identity="deterministic-rule-reviewer-v1",
        reviewer_prompt_version="reviewer_fixture_v1",
        candidate_reference="candidate_fixture_v1",
        critique_reference="critique_fixture_v1",
        repair_references=(),
        trajectory_reference="trajectory_fixture_v1",
        audit_status=AuditStatus.NOT_REQUIRED,
        parent_scenario_id=None,
        counterfactual_transform_id=None,
    )


def _quality() -> DecisionQuality:
    return DecisionQuality(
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
        semantic_cluster_id="cluster_timestamp_check_v1",
        token_count=128,
        context_limit=2048,
        context_policy_version="context_policy_v1",
        release_status=ReleaseStatus.ACCEPTED,
    )


def _record() -> DecisionStateRecord:
    return DecisionStateRecord.create(
        dataset_version=DATASET_VERSION,
        scenario_id=SCENARIO_ID,
        structural_group_id=GROUP_ID,
        split=BenchmarkSplit.DEVELOPMENT,
        source_type=SourceType.DETERMINISTIC_FIXTURE,
        source_refs=("fixture:adr14_contract_v1",),
        taxonomy=_taxonomy(),
        input_state=_input_state(),
        behavior_rubric=_rubric(),
        target_response=_target(),
        provenance=_provenance(),
        quality=_quality(),
    )


def test_decision_state_contract_serializes_deterministically() -> None:
    first = _record()
    second = _record()

    assert first.example_id == second.example_id
    assert first.to_dict() == second.to_dict()
    assert canonical_json(first) == canonical_json(second)
    assert first.to_dict()["taxonomy"]["difficulty_band"] == "easy"
    assert first.to_dict()["target_response"]["terminal_state"] == "continue"


def test_split_and_release_manifests_are_deterministic() -> None:
    record = _record()
    record_checksum = hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()
    split_manifest = DatasetSplitManifest.create(
        dataset_version=DATASET_VERSION,
        split_counts={"development": 1, "validation": 0, "holdout": 0},
        structural_group_counts={"development": 1, "validation": 0, "holdout": 0},
        validation_sha256=SHA256_B,
        holdout_sha256=SHA256_C,
        holdout_exposure_count=0,
    )
    release_manifest = DatasetReleaseManifest.create(
        dataset_version=DATASET_VERSION,
        taxonomy_version="adr14_taxonomy_v1",
        formatter_version="decision_state_formatter_v1",
        record_checksums={record.example_id: record_checksum},
        split_manifest=split_manifest,
        validator_versions=("decision_contract_validator:1",),
        provenance_report_sha256=SHA256_C,
        release_status=ReleaseStatus.ACCEPTED,
    )

    assert split_manifest.record_count == 1
    assert release_manifest.record_count == 1
    assert release_manifest.structural_group_count == 1
    assert release_manifest == DatasetReleaseManifest.create(
        dataset_version=DATASET_VERSION,
        taxonomy_version="adr14_taxonomy_v1",
        formatter_version="decision_state_formatter_v1",
        record_checksums={record.example_id: record_checksum},
        split_manifest=split_manifest,
        validator_versions=("decision_contract_validator:1",),
        provenance_report_sha256=SHA256_C,
        release_status=ReleaseStatus.ACCEPTED,
    )


def test_contract_rejects_missing_evidence_and_incomplete_provenance() -> None:
    with pytest.raises(ValueError, match="deterministic_evidence_bundle"):
        replace(_input_state(), deterministic_evidence_bundle={})

    with pytest.raises(ValueError, match="generator_prompt_version"):
        replace(_provenance(), generator_prompt_version="")

    with pytest.raises(ValueError, match="validation results"):
        replace(_quality(), validator_results=())


def test_contract_rejects_unknown_taxonomy_and_invalid_terminal_state() -> None:
    with pytest.raises(TypeError, match="difficulty_band"):
        replace(
            _taxonomy(),
            difficulty_band=cast(DifficultyBand, "expert"),
        )

    with pytest.raises(TypeError, match="expected_terminal_state"):
        replace(
            _rubric(),
            expected_terminal_state=cast(BenchmarkTerminalBehavior, "launch"),
        )


def test_record_rejects_target_outside_the_behavior_rubric() -> None:
    with pytest.raises(ValueError, match="accepted action"):
        replace(_record(), target_response=replace(_target(), selected_action=RequestedAction.STOP))

    with pytest.raises(ValueError, match="expected terminal state"):
        replace(
            _record(),
            target_response=replace(
                _target(), terminal_state=BenchmarkTerminalBehavior.STOP
            ),
        )
