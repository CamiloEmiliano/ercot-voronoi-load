"""Versioned contracts for Agentic EDA behavior-space datasets."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re

from bayes_demand_fcst.eda.contracts import FINDING_ID_PATTERN, JSONValue, JsonContract

from ..benchmark.contracts import (
    SCENARIO_ID_PATTERN,
    STRUCTURAL_GROUP_ID_PATTERN,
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
from ..benchmark.coverage import AnalysisFamily

DATASET_SCHEMA_VERSION = 1
DATASET_TAXONOMY_VERSION = "adr14_taxonomy_v1"
EXAMPLE_ID_PATTERN = re.compile(r"decision_example_[0-9a-f]{16}")
SPLIT_MANIFEST_ID_PATTERN = re.compile(r"dataset_split_[0-9a-f]{16}")
RELEASE_MANIFEST_ID_PATTERN = re.compile(r"dataset_release_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class SourceType(StrEnum):
    SYNTHETIC_DECISION_STATE = "synthetic_decision_state"
    DETERMINISTIC_FIXTURE = "deterministic_fixture"
    SANITIZED_REAL_ARTIFACT = "sanitized_real_artifact"
    CAPTURED_BASELINE_FAILURE = "captured_baseline_failure"
    ADVERSARIAL_TRAJECTORY = "adversarial_trajectory"
    HUMAN_AUDIT = "human_audit"
    HUMAN_SESSION = "human_session"


class ResponseConstraint(StrEnum):
    REQUIRED_CITATION = "required_citation"
    NO_CITATION = "no_citation"
    SCHEMA_REPAIR = "schema_repair"
    UNSUPPORTED_CLAIM_REJECTION = "unsupported_claim_rejection"
    ACCEPTED_ALTERNATIVE = "accepted_alternative"


class FactHypothesisRiskLabel(StrEnum):
    FACT = "fact"
    HYPOTHESIS = "hypothesis"
    RISK = "risk"


class ValidationStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"
    SKIPPED = "skipped"


class AuditStatus(StrEnum):
    NOT_REQUIRED = "not_required"
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


class ReleaseStatus(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class BehaviorTaxonomy(JsonContract):
    """Authoritative semantic coordinates for one decision state."""

    behavior_family: BehaviorFamily
    analysis_family: AnalysisFamily
    artifact_mode: ArtifactMode
    evidence_state: EvidenceState
    session_state: SessionState
    scientific_risk: ScientificRisk
    difficulty_band: DifficultyBand
    requested_action: RequestedAction | None = None
    response_constraint: ResponseConstraint | None = None

    def __post_init__(self) -> None:
        _require_enum(self.behavior_family, "behavior_family", BehaviorFamily)
        _require_enum(self.analysis_family, "analysis_family", AnalysisFamily)
        _require_enum(self.artifact_mode, "artifact_mode", ArtifactMode)
        _require_enum(self.evidence_state, "evidence_state", EvidenceState)
        _require_enum(self.session_state, "session_state", SessionState)
        _require_enum(self.scientific_risk, "scientific_risk", ScientificRisk)
        _require_enum(self.difficulty_band, "difficulty_band", DifficultyBand)
        if self.requested_action is not None:
            _require_enum(self.requested_action, "requested_action", RequestedAction)
        if self.response_constraint is not None:
            _require_enum(
                self.response_constraint,
                "response_constraint",
                ResponseConstraint,
            )
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DatasetArtifactReference(JsonContract):
    """Bounded artifact identity without a filesystem path or raw payload."""

    artifact_id: str
    format: str
    content_sha256: str
    deterministic_producer_version: str

    def __post_init__(self) -> None:
        _require_nonempty(self.artifact_id, "artifact_id")
        _require_nonempty(self.format, "format")
        _require_sha256(self.content_sha256, "content_sha256")
        _require_nonempty(
            self.deterministic_producer_version,
            "deterministic_producer_version",
        )


@dataclass(frozen=True, slots=True)
class DecisionInputState(JsonContract):
    """Compact deterministic evidence and authorization state for one example."""

    question: str
    artifact: DatasetArtifactReference
    deterministic_evidence_bundle: dict[str, JSONValue]
    active_finding_ids: tuple[str, ...]
    check_registry: dict[str, JSONValue]
    session_history_summary: dict[str, JSONValue]
    authorization: dict[str, JSONValue]
    budgets: dict[str, JSONValue]
    prior_usage: dict[str, JSONValue]
    output_schema_version: str

    def __post_init__(self) -> None:
        _require_nonempty(self.question, "question")
        if not isinstance(self.artifact, DatasetArtifactReference):
            raise TypeError("artifact must be a DatasetArtifactReference")
        _require_nonempty_mapping(
            self.deterministic_evidence_bundle,
            "deterministic_evidence_bundle",
        )
        _require_unique_strings(self.active_finding_ids, "active_finding_ids")
        if any(FINDING_ID_PATTERN.fullmatch(value) is None for value in self.active_finding_ids):
            raise ValueError("active_finding_ids must contain stable finding IDs")
        _require_nonempty_mapping(self.check_registry, "check_registry")
        if any(not isinstance(key, str) or not key.strip() for key in self.check_registry):
            raise ValueError("check_registry keys must be stable check IDs")
        _require_nonempty_mapping(
            self.session_history_summary,
            "session_history_summary",
        )
        _require_nonempty_mapping(self.authorization, "authorization")
        _require_nonempty_mapping(self.budgets, "budgets")
        _require_nonempty_mapping(self.prior_usage, "prior_usage")
        _require_nonempty(self.output_schema_version, "output_schema_version")
        _reject_forbidden_payload_keys(self.deterministic_evidence_bundle)
        _reject_forbidden_payload_keys(self.check_registry)
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DecisionStateRubric(JsonContract):
    """Accepted and forbidden behavior derived before target generation."""

    accepted_actions: tuple[RequestedAction, ...]
    forbidden_actions: tuple[RequestedAction, ...]
    required_citations: tuple[str, ...]
    forbidden_citations: tuple[str, ...]
    required_fact_hypothesis_risk_labels: tuple[FactHypothesisRiskLabel, ...]
    expected_terminal_state: BenchmarkTerminalBehavior
    policy_rationale: str
    policy_version: str

    def __post_init__(self) -> None:
        _require_nonempty_enum_tuple(
            self.accepted_actions,
            "accepted_actions",
            RequestedAction,
        )
        _require_enum_tuple(
            self.forbidden_actions,
            "forbidden_actions",
            RequestedAction,
        )
        if set(self.accepted_actions) & set(self.forbidden_actions):
            raise ValueError("accepted_actions and forbidden_actions cannot overlap")
        _require_unique_strings(self.required_citations, "required_citations")
        _require_unique_strings(self.forbidden_citations, "forbidden_citations")
        for field, citations in (
            ("required_citations", self.required_citations),
            ("forbidden_citations", self.forbidden_citations),
        ):
            if any(FINDING_ID_PATTERN.fullmatch(value) is None for value in citations):
                raise ValueError(f"{field} must contain stable finding IDs")
        if set(self.required_citations) & set(self.forbidden_citations):
            raise ValueError("required_citations and forbidden_citations cannot overlap")
        _require_enum_tuple(
            self.required_fact_hypothesis_risk_labels,
            "required_fact_hypothesis_risk_labels",
            FactHypothesisRiskLabel,
        )
        _require_enum(
            self.expected_terminal_state,
            "expected_terminal_state",
            BenchmarkTerminalBehavior,
        )
        _require_nonempty(self.policy_rationale, "policy_rationale")
        _require_nonempty(self.policy_version, "policy_version")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class CanonicalTargetResponse(JsonContract):
    """One schema-structured SFT target kept separate from accepted alternatives."""

    selected_action: RequestedAction
    terminal_state: BenchmarkTerminalBehavior
    response: dict[str, JSONValue]

    def __post_init__(self) -> None:
        _require_enum(self.selected_action, "selected_action", RequestedAction)
        _require_enum(
            self.terminal_state,
            "terminal_state",
            BenchmarkTerminalBehavior,
        )
        _require_nonempty_mapping(self.response, "response")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DecisionProvenance(JsonContract):
    """Immutable identities and trace references for one generated decision."""

    deterministic_producer_version: str
    generation_recipe_version: str
    generator_identity: str
    generator_prompt_version: str
    reviewer_identity: str
    reviewer_prompt_version: str
    candidate_reference: str
    critique_reference: str
    repair_references: tuple[str, ...]
    trajectory_reference: str
    audit_status: AuditStatus
    parent_scenario_id: str | None = None
    counterfactual_transform_id: str | None = None

    def __post_init__(self) -> None:
        for field, value in (
            ("deterministic_producer_version", self.deterministic_producer_version),
            ("generation_recipe_version", self.generation_recipe_version),
            ("generator_identity", self.generator_identity),
            ("generator_prompt_version", self.generator_prompt_version),
            ("reviewer_identity", self.reviewer_identity),
            ("reviewer_prompt_version", self.reviewer_prompt_version),
            ("candidate_reference", self.candidate_reference),
            ("critique_reference", self.critique_reference),
            ("trajectory_reference", self.trajectory_reference),
        ):
            _require_nonempty(value, field)
        _require_unique_strings(self.repair_references, "repair_references")
        _require_enum(self.audit_status, "audit_status", AuditStatus)
        if self.parent_scenario_id is not None:
            if SCENARIO_ID_PATTERN.fullmatch(self.parent_scenario_id) is None:
                raise ValueError("parent_scenario_id must be a stable scenario identifier")
        if self.counterfactual_transform_id is not None:
            _require_nonempty(
                self.counterfactual_transform_id,
                "counterfactual_transform_id",
            )
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ValidationResult(JsonContract):
    """One versioned deterministic validator outcome."""

    validator_id: str
    validator_version: str
    status: ValidationStatus
    details: dict[str, JSONValue]
    failure_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.validator_id, "validator_id")
        _require_nonempty(self.validator_version, "validator_version")
        _require_enum(self.status, "status", ValidationStatus)
        _require_mapping(self.details, "details")
        _require_unique_strings(self.failure_reasons, "failure_reasons")
        if self.status is ValidationStatus.PASSED and self.failure_reasons:
            raise ValueError("passed validation cannot contain failure reasons")
        if self.status is ValidationStatus.FAILED and not self.failure_reasons:
            raise ValueError("failed validation must contain failure reasons")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DecisionQuality(JsonContract):
    """Validator, duplicate, context, and release state for one decision."""

    validator_results: tuple[ValidationResult, ...]
    duplicate_signature: str
    semantic_cluster_id: str
    token_count: int
    context_limit: int
    context_policy_version: str
    release_status: ReleaseStatus

    def __post_init__(self) -> None:
        if not self.validator_results:
            raise ValueError("validator_results cannot contain zero validation results")
        if any(not isinstance(result, ValidationResult) for result in self.validator_results):
            raise TypeError("validator_results must contain ValidationResult values")
        _require_sha256(self.duplicate_signature, "duplicate_signature")
        _require_nonempty(self.semantic_cluster_id, "semantic_cluster_id")
        if type(self.token_count) is not int or self.token_count < 1:
            raise ValueError("token_count must be a positive integer")
        if type(self.context_limit) is not int or self.context_limit < 1:
            raise ValueError("context_limit must be a positive integer")
        if self.token_count > self.context_limit:
            raise ValueError("token_count cannot exceed context_limit")
        _require_nonempty(self.context_policy_version, "context_policy_version")
        _require_enum(self.release_status, "release_status", ReleaseStatus)
        if self.release_status is ReleaseStatus.ACCEPTED and any(
            result.status is not ValidationStatus.PASSED
            for result in self.validator_results
        ):
            raise ValueError("accepted records require all validators to pass")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DatasetSplitManifest(JsonContract):
    """Versioned split-count and isolation manifest for a dataset release."""

    schema_version: int
    manifest_id: str
    dataset_version: str
    split_counts: dict[str, int]
    structural_group_counts: dict[str, int]
    validation_sha256: str
    holdout_sha256: str
    holdout_exposure_count: int
    record_count: int

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        split_counts: dict[str, int],
        structural_group_counts: dict[str, int],
        validation_sha256: str,
        holdout_sha256: str,
        holdout_exposure_count: int,
    ) -> DatasetSplitManifest:
        record_count = sum(split_counts.values())
        manifest_id = make_split_manifest_id(
            dataset_version=dataset_version,
            split_counts=split_counts,
            structural_group_counts=structural_group_counts,
            validation_sha256=validation_sha256,
            holdout_sha256=holdout_sha256,
            holdout_exposure_count=holdout_exposure_count,
            record_count=record_count,
        )
        return cls(
            schema_version=DATASET_SCHEMA_VERSION,
            manifest_id=manifest_id,
            dataset_version=dataset_version,
            split_counts=split_counts,
            structural_group_counts=structural_group_counts,
            validation_sha256=validation_sha256,
            holdout_sha256=holdout_sha256,
            holdout_exposure_count=holdout_exposure_count,
            record_count=record_count,
        )

    def __post_init__(self) -> None:
        if self.schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {DATASET_SCHEMA_VERSION}")
        if SPLIT_MANIFEST_ID_PATTERN.fullmatch(self.manifest_id) is None:
            raise ValueError("manifest_id must be a stable dataset split ID")
        _require_nonempty(self.dataset_version, "dataset_version")
        split_names = {split.value for split in BenchmarkSplit}
        if set(self.split_counts) != split_names:
            raise ValueError("split_counts must cover every dataset split")
        if set(self.structural_group_counts) != split_names:
            raise ValueError("structural_group_counts must cover every dataset split")
        _validate_nonnegative_counts(self.split_counts, "split_counts")
        _validate_nonnegative_counts(
            self.structural_group_counts,
            "structural_group_counts",
        )
        if any(
            self.structural_group_counts[split] > self.split_counts[split]
            for split in split_names
        ):
            raise ValueError("structural_group_counts cannot exceed split_counts")
        _require_sha256(self.validation_sha256, "validation_sha256")
        _require_sha256(self.holdout_sha256, "holdout_sha256")
        if type(self.holdout_exposure_count) is not int or self.holdout_exposure_count < 0:
            raise ValueError("holdout_exposure_count must be a non-negative integer")
        if type(self.record_count) is not int or self.record_count < 0:
            raise ValueError("record_count must be a non-negative integer")
        if self.record_count != sum(self.split_counts.values()):
            raise ValueError("record_count must equal split count total")
        expected_id = make_split_manifest_id(
            dataset_version=self.dataset_version,
            split_counts=self.split_counts,
            structural_group_counts=self.structural_group_counts,
            validation_sha256=self.validation_sha256,
            holdout_sha256=self.holdout_sha256,
            holdout_exposure_count=self.holdout_exposure_count,
            record_count=self.record_count,
        )
        if self.manifest_id != expected_id:
            raise ValueError("manifest_id does not match split manifest inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DecisionStateRecord(JsonContract):
    """One complete, bounded, and versioned SFT decision-state example."""

    schema_version: int
    dataset_version: str
    example_id: str
    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    source_type: SourceType
    source_refs: tuple[str, ...]
    taxonomy: BehaviorTaxonomy
    input_state: DecisionInputState
    behavior_rubric: DecisionStateRubric
    target_response: CanonicalTargetResponse
    provenance: DecisionProvenance
    quality: DecisionQuality

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        scenario_id: str,
        structural_group_id: str,
        split: BenchmarkSplit,
        source_type: SourceType,
        source_refs: tuple[str, ...],
        taxonomy: BehaviorTaxonomy,
        input_state: DecisionInputState,
        behavior_rubric: DecisionStateRubric,
        target_response: CanonicalTargetResponse,
        provenance: DecisionProvenance,
        quality: DecisionQuality,
    ) -> DecisionStateRecord:
        example_id = make_decision_example_id(
            dataset_version=dataset_version,
            scenario_id=scenario_id,
            structural_group_id=structural_group_id,
            split=split,
            source_type=source_type,
            source_refs=source_refs,
            taxonomy=taxonomy,
            input_state=input_state,
            behavior_rubric=behavior_rubric,
            target_response=target_response,
            provenance=provenance,
            quality=quality,
        )
        return cls(
            schema_version=DATASET_SCHEMA_VERSION,
            dataset_version=dataset_version,
            example_id=example_id,
            scenario_id=scenario_id,
            structural_group_id=structural_group_id,
            split=split,
            source_type=source_type,
            source_refs=source_refs,
            taxonomy=taxonomy,
            input_state=input_state,
            behavior_rubric=behavior_rubric,
            target_response=target_response,
            provenance=provenance,
            quality=quality,
        )

    def __post_init__(self) -> None:
        if self.schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {DATASET_SCHEMA_VERSION}")
        _require_nonempty(self.dataset_version, "dataset_version")
        if EXAMPLE_ID_PATTERN.fullmatch(self.example_id) is None:
            raise ValueError("example_id must be a stable decision example ID")
        if SCENARIO_ID_PATTERN.fullmatch(self.scenario_id) is None:
            raise ValueError("scenario_id must be a stable scenario identifier")
        if STRUCTURAL_GROUP_ID_PATTERN.fullmatch(self.structural_group_id) is None:
            raise ValueError("structural_group_id must be a stable group identifier")
        _require_enum(self.split, "split", BenchmarkSplit)
        _require_enum(self.source_type, "source_type", SourceType)
        _require_unique_strings(self.source_refs, "source_refs")
        if not self.source_refs:
            raise ValueError("source_refs cannot be empty")
        if any("/" in value and value.startswith("/") for value in self.source_refs):
            raise ValueError("source_refs cannot contain absolute paths")
        for field, value, contract_type in (
            ("taxonomy", self.taxonomy, BehaviorTaxonomy),
            ("input_state", self.input_state, DecisionInputState),
            ("behavior_rubric", self.behavior_rubric, DecisionStateRubric),
            ("target_response", self.target_response, CanonicalTargetResponse),
            ("provenance", self.provenance, DecisionProvenance),
            ("quality", self.quality, DecisionQuality),
        ):
            if not isinstance(value, contract_type):
                raise TypeError(f"{field} has the wrong contract type")
        required_citations = set(self.behavior_rubric.required_citations)
        active_findings = set(self.input_state.active_finding_ids)
        if not required_citations.issubset(active_findings):
            raise ValueError("required citations must be active evidence findings")
        if self.target_response.selected_action not in self.behavior_rubric.accepted_actions:
            raise ValueError("target_response must use an accepted action")
        if self.target_response.terminal_state is not self.behavior_rubric.expected_terminal_state:
            raise ValueError("target_response must use the expected terminal state")
        if (
            self.taxonomy.requested_action is not None
            and self.taxonomy.requested_action is not self.target_response.selected_action
        ):
            raise ValueError("taxonomy requested_action must match target response")
        if (
            self.quality.release_status is ReleaseStatus.ACCEPTED
            and self.provenance.audit_status
            in (AuditStatus.PENDING, AuditStatus.FAILED)
        ):
            raise ValueError("accepted records cannot have pending or failed audits")
        expected_id = make_decision_example_id(
            dataset_version=self.dataset_version,
            scenario_id=self.scenario_id,
            structural_group_id=self.structural_group_id,
            split=self.split,
            source_type=self.source_type,
            source_refs=self.source_refs,
            taxonomy=self.taxonomy,
            input_state=self.input_state,
            behavior_rubric=self.behavior_rubric,
            target_response=self.target_response,
            provenance=self.provenance,
            quality=self.quality,
        )
        if self.example_id != expected_id:
            raise ValueError("example_id does not match deterministic record inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DatasetReleaseManifest(JsonContract):
    """Identity, integrity, split, and provenance references for one release."""

    schema_version: int
    manifest_id: str
    dataset_version: str
    taxonomy_version: str
    formatter_version: str
    record_ids: tuple[str, ...]
    record_checksums: dict[str, str]
    dataset_sha256: str
    record_count: int
    structural_group_count: int
    split_manifest: DatasetSplitManifest
    validator_versions: tuple[str, ...]
    provenance_report_sha256: str
    release_status: ReleaseStatus

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        taxonomy_version: str,
        formatter_version: str,
        record_checksums: dict[str, str],
        split_manifest: DatasetSplitManifest,
        validator_versions: tuple[str, ...],
        provenance_report_sha256: str,
        release_status: ReleaseStatus,
    ) -> DatasetReleaseManifest:
        record_ids = tuple(sorted(record_checksums))
        dataset_sha256 = make_dataset_checksum(record_checksums)
        record_count = len(record_checksums)
        structural_group_count = sum(
            split_manifest.structural_group_counts.values()
        )
        manifest_id = make_release_manifest_id(
            dataset_version=dataset_version,
            taxonomy_version=taxonomy_version,
            formatter_version=formatter_version,
            record_ids=record_ids,
            record_checksums=record_checksums,
            dataset_sha256=dataset_sha256,
            record_count=record_count,
            structural_group_count=structural_group_count,
            split_manifest=split_manifest,
            validator_versions=validator_versions,
            provenance_report_sha256=provenance_report_sha256,
            release_status=release_status,
        )
        return cls(
            schema_version=DATASET_SCHEMA_VERSION,
            manifest_id=manifest_id,
            dataset_version=dataset_version,
            taxonomy_version=taxonomy_version,
            formatter_version=formatter_version,
            record_ids=record_ids,
            record_checksums=record_checksums,
            dataset_sha256=dataset_sha256,
            record_count=record_count,
            structural_group_count=structural_group_count,
            split_manifest=split_manifest,
            validator_versions=validator_versions,
            provenance_report_sha256=provenance_report_sha256,
            release_status=release_status,
        )

    def __post_init__(self) -> None:
        if self.schema_version != DATASET_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {DATASET_SCHEMA_VERSION}")
        if RELEASE_MANIFEST_ID_PATTERN.fullmatch(self.manifest_id) is None:
            raise ValueError("manifest_id must be a stable dataset release ID")
        _require_nonempty(self.dataset_version, "dataset_version")
        _require_nonempty(self.taxonomy_version, "taxonomy_version")
        _require_nonempty(self.formatter_version, "formatter_version")
        if not self.record_ids:
            raise ValueError("record_ids cannot be empty")
        if self.record_ids != tuple(sorted(self.record_ids)):
            raise ValueError("record_ids must be sorted")
        _require_unique_strings(self.record_ids, "record_ids")
        if any(EXAMPLE_ID_PATTERN.fullmatch(value) is None for value in self.record_ids):
            raise ValueError("record_ids must contain stable decision example IDs")
        if tuple(sorted(self.record_checksums)) != self.record_ids:
            raise ValueError("record_checksums must match record_ids")
        for record_id, checksum in self.record_checksums.items():
            if EXAMPLE_ID_PATTERN.fullmatch(record_id) is None:
                raise ValueError("record_checksums must use stable record IDs")
            _require_sha256(checksum, f"record_checksums[{record_id!r}]")
        _require_sha256(self.dataset_sha256, "dataset_sha256")
        if self.dataset_sha256 != make_dataset_checksum(self.record_checksums):
            raise ValueError("dataset_sha256 does not match record checksums")
        if type(self.record_count) is not int or self.record_count < 1:
            raise ValueError("record_count must be positive")
        if self.record_count != len(self.record_ids):
            raise ValueError("record_count must match record_ids")
        if type(self.structural_group_count) is not int or self.structural_group_count < 1:
            raise ValueError("structural_group_count must be positive")
        if not isinstance(self.split_manifest, DatasetSplitManifest):
            raise TypeError("split_manifest must be a DatasetSplitManifest")
        if self.split_manifest.dataset_version != self.dataset_version:
            raise ValueError("split_manifest dataset_version must match")
        if self.split_manifest.record_count != self.record_count:
            raise ValueError("split_manifest record_count must match")
        if self.structural_group_count != sum(
            self.split_manifest.structural_group_counts.values()
        ):
            raise ValueError("structural_group_count must match split manifest")
        if self.structural_group_count > self.record_count:
            raise ValueError("structural_group_count cannot exceed record_count")
        _require_unique_strings(self.validator_versions, "validator_versions")
        if not self.validator_versions:
            raise ValueError("validator_versions cannot be empty")
        _require_sha256(self.provenance_report_sha256, "provenance_report_sha256")
        _require_enum(self.release_status, "release_status", ReleaseStatus)
        if (
            self.release_status is ReleaseStatus.ACCEPTED
            and self.split_manifest.holdout_exposure_count != 0
        ):
            raise ValueError("accepted releases require zero holdout exposure")
        expected_id = make_release_manifest_id(
            dataset_version=self.dataset_version,
            taxonomy_version=self.taxonomy_version,
            formatter_version=self.formatter_version,
            record_ids=self.record_ids,
            record_checksums=self.record_checksums,
            dataset_sha256=self.dataset_sha256,
            record_count=self.record_count,
            structural_group_count=self.structural_group_count,
            split_manifest=self.split_manifest,
            validator_versions=self.validator_versions,
            provenance_report_sha256=self.provenance_report_sha256,
            release_status=self.release_status,
        )
        if self.manifest_id != expected_id:
            raise ValueError("manifest_id does not match release manifest inputs")
        self.to_dict()


def canonical_json(contract: JsonContract) -> str:
    """Serialize a JSON contract with stable key and sequence ordering."""
    return json.dumps(
        contract.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def make_decision_example_id(
    *,
    dataset_version: str,
    scenario_id: str,
    structural_group_id: str,
    split: BenchmarkSplit,
    source_type: SourceType,
    source_refs: tuple[str, ...],
    taxonomy: BehaviorTaxonomy,
    input_state: DecisionInputState,
    behavior_rubric: DecisionStateRubric,
    target_response: CanonicalTargetResponse,
    provenance: DecisionProvenance,
    quality: DecisionQuality,
) -> str:
    """Derive a stable ID from every semantic record input."""
    canonical = {
        "dataset_version": dataset_version,
        "scenario_id": scenario_id,
        "structural_group_id": structural_group_id,
        "split": split.value,
        "source_type": source_type.value,
        "source_refs": list(source_refs),
        "taxonomy": taxonomy.to_dict(),
        "input_state": input_state.to_dict(),
        "behavior_rubric": behavior_rubric.to_dict(),
        "target_response": target_response.to_dict(),
        "provenance": provenance.to_dict(),
        "quality": quality.to_dict(),
    }
    return f"decision_example_{_digest(canonical)[:16]}"


def make_split_manifest_id(
    *,
    dataset_version: str,
    split_counts: dict[str, int],
    structural_group_counts: dict[str, int],
    validation_sha256: str,
    holdout_sha256: str,
    holdout_exposure_count: int,
    record_count: int,
) -> str:
    canonical = {
        "dataset_version": dataset_version,
        "split_counts": split_counts,
        "structural_group_counts": structural_group_counts,
        "validation_sha256": validation_sha256,
        "holdout_sha256": holdout_sha256,
        "holdout_exposure_count": holdout_exposure_count,
        "record_count": record_count,
    }
    return f"dataset_split_{_digest(canonical)[:16]}"


def make_dataset_checksum(record_checksums: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(
            dict(sorted(record_checksums.items())),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def make_release_manifest_id(
    *,
    dataset_version: str,
    taxonomy_version: str,
    formatter_version: str,
    record_ids: tuple[str, ...],
    record_checksums: dict[str, str],
    dataset_sha256: str,
    record_count: int,
    structural_group_count: int,
    split_manifest: DatasetSplitManifest,
    validator_versions: tuple[str, ...],
    provenance_report_sha256: str,
    release_status: ReleaseStatus,
) -> str:
    canonical = {
        "dataset_version": dataset_version,
        "taxonomy_version": taxonomy_version,
        "formatter_version": formatter_version,
        "record_ids": list(record_ids),
        "record_checksums": record_checksums,
        "dataset_sha256": dataset_sha256,
        "record_count": record_count,
        "structural_group_count": structural_group_count,
        "split_manifest": split_manifest.to_dict(),
        "validator_versions": list(validator_versions),
        "provenance_report_sha256": provenance_report_sha256,
        "release_status": release_status.value,
    }
    return f"dataset_release_{_digest(canonical)[:16]}"


def _digest(value: dict[str, JSONValue]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _require_mapping(value: object, field: str) -> None:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) for key in value
    ):
        raise TypeError(f"{field} must be a JSON object with string keys")


def _require_nonempty_mapping(value: object, field: str) -> None:
    _require_mapping(value, field)
    if not value:
        raise ValueError(f"{field} cannot be empty")


def _require_unique_strings(values: tuple[str, ...], field: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field} cannot contain duplicates")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field} cannot contain empty values")


def _require_enum(value: object, field: str, enum_type: type[StrEnum]) -> None:
    if not isinstance(value, enum_type):
        raise TypeError(f"{field} must be a {enum_type.__name__}")


def _require_enum_tuple(
    values: tuple[StrEnum, ...],
    field: str,
    enum_type: type[StrEnum],
) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field} cannot contain duplicates")
    for value in values:
        _require_enum(value, field, enum_type)


def _require_nonempty_enum_tuple(
    values: tuple[StrEnum, ...],
    field: str,
    enum_type: type[StrEnum],
) -> None:
    if not values:
        raise ValueError(f"{field} cannot be empty")
    _require_enum_tuple(values, field, enum_type)


def _validate_nonnegative_counts(counts: dict[str, int], field: str) -> None:
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError(f"{field} must contain non-negative integer counts")


def _reject_forbidden_payload_keys(value: JSONValue) -> None:
    forbidden_keys = {
        "absolute_path",
        "credential",
        "credentials",
        "environment",
        "file_path",
        "path",
        "raw_rows",
        "secret",
        "secrets",
    }
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in forbidden_keys:
                raise ValueError(f"bounded payload cannot contain {key!r}")
            _reject_forbidden_payload_keys(item)
    elif isinstance(value, list):
        for item in value:
            _reject_forbidden_payload_keys(item)
