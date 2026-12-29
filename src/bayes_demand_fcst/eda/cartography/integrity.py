"""Frozen split, lineage, duplicate, and isolation integrity for ADR-00014."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Iterable

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from ..benchmark.contracts import (
    SCENARIO_ID_PATTERN,
    STRUCTURAL_GROUP_ID_PATTERN,
    BenchmarkSplit,
)
from .contracts import (
    EXAMPLE_ID_PATTERN,
    SHA256_PATTERN,
    DatasetSplitManifest,
    DecisionStateRecord,
    canonical_json,
)

INTEGRITY_SCHEMA_VERSION = 1
PRIVACY_POLICY_VERSION = "adr14_dataset_privacy_v1"
DUPLICATE_POLICY_VERSION = "adr14_duplicate_policy_v1"
ASSIGNMENT_ID_PATTERN = re.compile(r"split_assignment_[0-9a-f]{16}")
ISOLATION_MANIFEST_ID_PATTERN = re.compile(r"dataset_isolation_[0-9a-f]{16}")
INTEGRITY_MANIFEST_ID_PATTERN = re.compile(r"dataset_integrity_[0-9a-f]{16}")
_FORBIDDEN_PRIVACY_KEYS = frozenset(
    {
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
)


class DatasetIntegrityError(ValueError):
    """A dataset violates frozen split, lineage, privacy, or duplicate policy."""


@dataclass(frozen=True, slots=True)
class StructuralGroupAssignment(JsonContract):
    """Frozen split ownership rooted in one source scenario."""

    schema_version: int
    assignment_id: str
    dataset_version: str
    root_scenario_id: str
    root_example_id: str
    structural_group_id: str
    split: BenchmarkSplit
    root_source_sha256: str
    lineage_sha256: str

    @classmethod
    def create(cls, record: DecisionStateRecord) -> StructuralGroupAssignment:
        if record.provenance.parent_scenario_id is not None:
            raise DatasetIntegrityError(
                "Structural assignments must be created from root scenarios"
            )
        root_source_sha256 = record_sha256(record)
        lineage_sha256 = _sha256(
            {
                "dataset_version": record.dataset_version,
                "root_scenario_id": record.scenario_id,
                "root_example_id": record.example_id,
                "structural_group_id": record.structural_group_id,
                "split": record.split.value,
                "root_source_sha256": root_source_sha256,
            }
        )
        assignment_id = f"split_assignment_{lineage_sha256[:16]}"
        return cls(
            schema_version=INTEGRITY_SCHEMA_VERSION,
            assignment_id=assignment_id,
            dataset_version=record.dataset_version,
            root_scenario_id=record.scenario_id,
            root_example_id=record.example_id,
            structural_group_id=record.structural_group_id,
            split=record.split,
            root_source_sha256=root_source_sha256,
            lineage_sha256=lineage_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != INTEGRITY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {INTEGRITY_SCHEMA_VERSION}")
        if ASSIGNMENT_ID_PATTERN.fullmatch(self.assignment_id) is None:
            raise ValueError("assignment_id must be a stable split assignment ID")
        if not self.dataset_version.strip():
            raise ValueError("dataset_version cannot be empty")
        if SCENARIO_ID_PATTERN.fullmatch(self.root_scenario_id) is None:
            raise ValueError("root_scenario_id must be a stable scenario identifier")
        if EXAMPLE_ID_PATTERN.fullmatch(self.root_example_id) is None:
            raise ValueError("root_example_id must be a stable decision example ID")
        if STRUCTURAL_GROUP_ID_PATTERN.fullmatch(self.structural_group_id) is None:
            raise ValueError("structural_group_id must be a stable group identifier")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        if SHA256_PATTERN.fullmatch(self.root_source_sha256) is None:
            raise ValueError("root_source_sha256 must be a lowercase SHA-256 digest")
        if SHA256_PATTERN.fullmatch(self.lineage_sha256) is None:
            raise ValueError("lineage_sha256 must be a lowercase SHA-256 digest")
        expected_lineage = _sha256(
            {
                "dataset_version": self.dataset_version,
                "root_scenario_id": self.root_scenario_id,
                "root_example_id": self.root_example_id,
                "structural_group_id": self.structural_group_id,
                "split": self.split.value,
                "root_source_sha256": self.root_source_sha256,
            }
        )
        if self.lineage_sha256 != expected_lineage:
            raise ValueError("lineage_sha256 does not match assignment inputs")
        if self.assignment_id != f"split_assignment_{expected_lineage[:16]}":
            raise ValueError("assignment_id does not match assignment inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class RecordLineage(JsonContract):
    """One record's resolved root, split, group, and inherited lineage hash."""

    example_id: str
    scenario_id: str
    parent_scenario_id: str | None
    root_scenario_id: str
    root_example_id: str
    structural_group_id: str
    split: BenchmarkSplit
    lineage_sha256: str
    depth: int

    def __post_init__(self) -> None:
        if EXAMPLE_ID_PATTERN.fullmatch(self.example_id) is None:
            raise ValueError("example_id must be a stable decision example ID")
        if SCENARIO_ID_PATTERN.fullmatch(self.scenario_id) is None:
            raise ValueError("scenario_id must be a stable scenario identifier")
        if self.parent_scenario_id is not None and (
            SCENARIO_ID_PATTERN.fullmatch(self.parent_scenario_id) is None
        ):
            raise ValueError("parent_scenario_id must be a stable scenario identifier")
        if SCENARIO_ID_PATTERN.fullmatch(self.root_scenario_id) is None:
            raise ValueError("root_scenario_id must be a stable scenario identifier")
        if EXAMPLE_ID_PATTERN.fullmatch(self.root_example_id) is None:
            raise ValueError("root_example_id must be a stable decision example ID")
        if STRUCTURAL_GROUP_ID_PATTERN.fullmatch(self.structural_group_id) is None:
            raise ValueError("structural_group_id must be a stable group identifier")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        if SHA256_PATTERN.fullmatch(self.lineage_sha256) is None:
            raise ValueError("lineage_sha256 must be a lowercase SHA-256 digest")
        if type(self.depth) is not int or self.depth < 0:
            raise ValueError("depth must be a non-negative integer")
        if self.depth == 0 and self.parent_scenario_id is not None:
            raise ValueError("root lineage cannot contain a parent")
        if self.depth > 0 and self.parent_scenario_id is None:
            raise ValueError("descendant lineage must contain a parent")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DatasetIsolationManifest(JsonContract):
    """Frozen validation/holdout identities and training-only generation inputs."""

    schema_version: int
    manifest_id: str
    dataset_version: str
    validation_record_ids: tuple[str, ...]
    holdout_record_ids: tuple[str, ...]
    validation_sha256: str
    holdout_sha256: str
    generation_input_ids: tuple[str, ...]
    generation_input_sha256: str
    holdout_exposure_count: int

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        validation_record_ids: tuple[str, ...],
        holdout_record_ids: tuple[str, ...],
        validation_sha256: str,
        holdout_sha256: str,
        generation_input_ids: tuple[str, ...],
    ) -> DatasetIsolationManifest:
        generation_input_sha256 = _sha256(list(generation_input_ids))
        canonical = {
            "dataset_version": dataset_version,
            "validation_record_ids": list(validation_record_ids),
            "holdout_record_ids": list(holdout_record_ids),
            "validation_sha256": validation_sha256,
            "holdout_sha256": holdout_sha256,
            "generation_input_ids": list(generation_input_ids),
            "generation_input_sha256": generation_input_sha256,
            "holdout_exposure_count": 0,
        }
        return cls(
            schema_version=INTEGRITY_SCHEMA_VERSION,
            manifest_id=f"dataset_isolation_{_sha256(canonical)[:16]}",
            dataset_version=dataset_version,
            validation_record_ids=validation_record_ids,
            holdout_record_ids=holdout_record_ids,
            validation_sha256=validation_sha256,
            holdout_sha256=holdout_sha256,
            generation_input_ids=generation_input_ids,
            generation_input_sha256=generation_input_sha256,
            holdout_exposure_count=0,
        )

    def __post_init__(self) -> None:
        if self.schema_version != INTEGRITY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {INTEGRITY_SCHEMA_VERSION}")
        if ISOLATION_MANIFEST_ID_PATTERN.fullmatch(self.manifest_id) is None:
            raise ValueError("manifest_id must be a stable dataset isolation ID")
        if not self.dataset_version.strip():
            raise ValueError("dataset_version cannot be empty")
        if not self.validation_record_ids:
            raise ValueError("validation_record_ids cannot be empty")
        if not self.holdout_record_ids:
            raise ValueError("holdout_record_ids cannot be empty")
        for field, record_ids in (
            ("validation_record_ids", self.validation_record_ids),
            ("holdout_record_ids", self.holdout_record_ids),
            ("generation_input_ids", self.generation_input_ids),
        ):
            if len(set(record_ids)) != len(record_ids):
                raise ValueError(f"{field} cannot contain duplicate IDs")
            if any(EXAMPLE_ID_PATTERN.fullmatch(value) is None for value in record_ids):
                raise ValueError(f"{field} must contain stable decision example IDs")
        if set(self.validation_record_ids) & set(self.holdout_record_ids):
            raise ValueError("validation and holdout IDs cannot overlap")
        if set(self.generation_input_ids) & (
            set(self.validation_record_ids) | set(self.holdout_record_ids)
        ):
            raise ValueError("generation inputs cannot contain validation or holdout IDs")
        for field, value in (
            ("validation_sha256", self.validation_sha256),
            ("holdout_sha256", self.holdout_sha256),
            ("generation_input_sha256", self.generation_input_sha256),
        ):
            if SHA256_PATTERN.fullmatch(value) is None:
                raise ValueError(f"{field} must be a lowercase SHA-256 digest")
        expected_input_sha256 = _sha256(list(self.generation_input_ids))
        if self.generation_input_sha256 != expected_input_sha256:
            raise ValueError("generation_input_sha256 does not match generation inputs")
        if self.holdout_exposure_count != 0:
            raise ValueError("frozen isolation requires zero holdout exposure")
        expected_id = _sha256(
            {
                "dataset_version": self.dataset_version,
                "validation_record_ids": list(self.validation_record_ids),
                "holdout_record_ids": list(self.holdout_record_ids),
                "validation_sha256": self.validation_sha256,
                "holdout_sha256": self.holdout_sha256,
                "generation_input_ids": list(self.generation_input_ids),
                "generation_input_sha256": self.generation_input_sha256,
                "holdout_exposure_count": self.holdout_exposure_count,
            }
        )
        if self.manifest_id != f"dataset_isolation_{expected_id[:16]}":
            raise ValueError("manifest_id does not match isolation inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DatasetIntegrityManifest(JsonContract):
    """Complete Stage 2 proof for one frozen dataset state."""

    schema_version: int
    manifest_id: str
    dataset_version: str
    assignments: tuple[StructuralGroupAssignment, ...]
    lineage_records: tuple[RecordLineage, ...]
    split_manifest: DatasetSplitManifest
    isolation_manifest: DatasetIsolationManifest
    exact_semantic_fingerprints: dict[str, str]
    near_semantic_fingerprints: dict[str, str]
    dataset_records_sha256: str
    privacy_policy_version: str
    duplicate_policy_version: str

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        assignments: tuple[StructuralGroupAssignment, ...],
        lineage_records: tuple[RecordLineage, ...],
        split_manifest: DatasetSplitManifest,
        isolation_manifest: DatasetIsolationManifest,
        exact_semantic_fingerprints: dict[str, str],
        near_semantic_fingerprints: dict[str, str],
        dataset_records_sha256: str,
    ) -> DatasetIntegrityManifest:
        canonical = {
            "dataset_version": dataset_version,
            "assignments": [item.to_dict() for item in assignments],
            "lineage_records": [item.to_dict() for item in lineage_records],
            "split_manifest": split_manifest.to_dict(),
            "isolation_manifest": isolation_manifest.to_dict(),
            "exact_semantic_fingerprints": exact_semantic_fingerprints,
            "near_semantic_fingerprints": near_semantic_fingerprints,
            "dataset_records_sha256": dataset_records_sha256,
            "privacy_policy_version": PRIVACY_POLICY_VERSION,
            "duplicate_policy_version": DUPLICATE_POLICY_VERSION,
        }
        return cls(
            schema_version=INTEGRITY_SCHEMA_VERSION,
            manifest_id=f"dataset_integrity_{_sha256(canonical)[:16]}",
            dataset_version=dataset_version,
            assignments=assignments,
            lineage_records=lineage_records,
            split_manifest=split_manifest,
            isolation_manifest=isolation_manifest,
            exact_semantic_fingerprints=exact_semantic_fingerprints,
            near_semantic_fingerprints=near_semantic_fingerprints,
            dataset_records_sha256=dataset_records_sha256,
            privacy_policy_version=PRIVACY_POLICY_VERSION,
            duplicate_policy_version=DUPLICATE_POLICY_VERSION,
        )

    def __post_init__(self) -> None:
        if self.schema_version != INTEGRITY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {INTEGRITY_SCHEMA_VERSION}")
        if INTEGRITY_MANIFEST_ID_PATTERN.fullmatch(self.manifest_id) is None:
            raise ValueError("manifest_id must be a stable dataset integrity ID")
        if not self.assignments:
            raise ValueError("assignments cannot be empty")
        if not self.lineage_records:
            raise ValueError("lineage_records cannot be empty")
        if not isinstance(self.split_manifest, DatasetSplitManifest):
            raise TypeError("split_manifest must be a DatasetSplitManifest")
        if not isinstance(self.isolation_manifest, DatasetIsolationManifest):
            raise TypeError("isolation_manifest must be a DatasetIsolationManifest")
        if self.split_manifest.dataset_version != self.dataset_version:
            raise ValueError("split_manifest dataset_version must match")
        if self.isolation_manifest.dataset_version != self.dataset_version:
            raise ValueError("isolation_manifest dataset_version must match")
        if self.privacy_policy_version != PRIVACY_POLICY_VERSION:
            raise ValueError("privacy_policy_version is unsupported")
        if self.duplicate_policy_version != DUPLICATE_POLICY_VERSION:
            raise ValueError("duplicate_policy_version is unsupported")
        for field, fingerprints in (
            ("exact_semantic_fingerprints", self.exact_semantic_fingerprints),
            ("near_semantic_fingerprints", self.near_semantic_fingerprints),
        ):
            if set(fingerprints) != {row.example_id for row in self.lineage_records}:
                raise ValueError(f"{field} must cover every lineage record")
            if any(SHA256_PATTERN.fullmatch(value) is None for value in fingerprints.values()):
                raise ValueError(f"{field} must contain SHA-256 digests")
        if SHA256_PATTERN.fullmatch(self.dataset_records_sha256) is None:
            raise ValueError("dataset_records_sha256 must be a lowercase SHA-256 digest")
        expected_id = _sha256(
            {
                "dataset_version": self.dataset_version,
                "assignments": [item.to_dict() for item in self.assignments],
                "lineage_records": [item.to_dict() for item in self.lineage_records],
                "split_manifest": self.split_manifest.to_dict(),
                "isolation_manifest": self.isolation_manifest.to_dict(),
                "exact_semantic_fingerprints": self.exact_semantic_fingerprints,
                "near_semantic_fingerprints": self.near_semantic_fingerprints,
                "dataset_records_sha256": self.dataset_records_sha256,
                "privacy_policy_version": self.privacy_policy_version,
                "duplicate_policy_version": self.duplicate_policy_version,
            }
        )
        if self.manifest_id != f"dataset_integrity_{expected_id[:16]}":
            raise ValueError("manifest_id does not match integrity inputs")
        self.to_dict()


def freeze_structural_assignments(
    root_records: Iterable[DecisionStateRecord],
) -> tuple[StructuralGroupAssignment, ...]:
    """Freeze disjoint split ownership from complete source scenarios."""
    records = tuple(root_records)
    if not records:
        raise DatasetIntegrityError("At least one root record is required")
    _require_one_dataset(records)
    assignments: list[StructuralGroupAssignment] = []
    group_splits: dict[str, BenchmarkSplit] = {}
    root_scenarios: set[str] = set()
    root_examples: set[str] = set()
    for record in records:
        if record.provenance.parent_scenario_id is not None:
            raise DatasetIntegrityError(
                f"Assignment source is not a root scenario: {record.scenario_id}"
            )
        if record.scenario_id in root_scenarios or record.example_id in root_examples:
            raise DatasetIntegrityError("Root scenarios and examples must be unique")
        previous_split = group_splits.get(record.structural_group_id)
        if previous_split is not None:
            raise DatasetIntegrityError(
                f"Structural group has multiple source assignments: {record.structural_group_id}"
            )
        group_splits[record.structural_group_id] = record.split
        root_scenarios.add(record.scenario_id)
        root_examples.add(record.example_id)
        assignments.append(StructuralGroupAssignment.create(record))
    _require_every_split({assignment.split for assignment in assignments})
    return tuple(sorted(assignments, key=lambda item: item.structural_group_id))


def build_dataset_integrity_manifest(
    records: Iterable[DecisionStateRecord],
    *,
    assignments: tuple[StructuralGroupAssignment, ...],
    generation_input_ids: tuple[str, ...],
) -> DatasetIntegrityManifest:
    """Validate and freeze Stage 2 split, lineage, duplicate, and isolation state."""
    record_tuple = tuple(records)
    if not record_tuple:
        raise DatasetIntegrityError("Dataset records cannot be empty")
    dataset_version = _require_one_dataset(record_tuple)
    assignment_map = _validate_assignments(assignments, dataset_version)
    records_by_scenario, records_by_example = _index_records(record_tuple)

    for assignment in assignments:
        root = records_by_scenario.get(assignment.root_scenario_id)
        if root is None or root.example_id != assignment.root_example_id:
            raise DatasetIntegrityError(
                f"Frozen root scenario is missing: {assignment.root_scenario_id}"
            )
        if root.structural_group_id != assignment.structural_group_id:
            raise DatasetIntegrityError(
                f"Frozen root structural group changed: {assignment.root_scenario_id}"
            )
        if root.split is not assignment.split:
            raise DatasetIntegrityError(
                f"Frozen root split changed: {assignment.root_scenario_id}"
            )
        if record_sha256(root) != assignment.root_source_sha256:
            raise DatasetIntegrityError(
                f"Frozen root source hash changed: {assignment.root_scenario_id}"
            )

    for record in record_tuple:
        validate_record_privacy(record)
        _require_frozen_group_assignment(record, assignment_map)

    lineage_records = tuple(
        sorted(
            (
                _resolve_record_lineage(
                    record,
                    records_by_scenario=records_by_scenario,
                    assignments=assignments,
                )
                for record in record_tuple
            ),
            key=lambda item: item.example_id,
        )
    )
    exact_fingerprints, near_fingerprints = validate_duplicate_integrity(
        record_tuple
    )
    generation_inputs = validate_generation_inputs(
        record_tuple, generation_input_ids
    )

    split_records: dict[BenchmarkSplit, tuple[DecisionStateRecord, ...]] = {
        split: tuple(record for record in record_tuple if record.split is split)
        for split in BenchmarkSplit
    }
    _require_every_split({split for split, values in split_records.items() if values})
    split_counts = {
        split.value: len(split_records[split]) for split in BenchmarkSplit
    }
    structural_group_counts = {
        split.value: len(
            {record.structural_group_id for record in split_records[split]}
        )
        for split in BenchmarkSplit
    }
    validation_sha256 = split_records_sha256(split_records[BenchmarkSplit.VALIDATION])
    holdout_sha256 = split_records_sha256(split_records[BenchmarkSplit.HOLDOUT])
    split_manifest = DatasetSplitManifest.create(
        dataset_version=dataset_version,
        split_counts=split_counts,
        structural_group_counts=structural_group_counts,
        validation_sha256=validation_sha256,
        holdout_sha256=holdout_sha256,
        holdout_exposure_count=0,
    )
    isolation_manifest = DatasetIsolationManifest.create(
        dataset_version=dataset_version,
        validation_record_ids=tuple(
            sorted(record.example_id for record in split_records[BenchmarkSplit.VALIDATION])
        ),
        holdout_record_ids=tuple(
            sorted(record.example_id for record in split_records[BenchmarkSplit.HOLDOUT])
        ),
        validation_sha256=validation_sha256,
        holdout_sha256=holdout_sha256,
        generation_input_ids=generation_inputs,
    )
    records_sha256 = split_records_sha256(record_tuple)
    return DatasetIntegrityManifest.create(
        dataset_version=dataset_version,
        assignments=tuple(
            sorted(assignments, key=lambda item: item.structural_group_id)
        ),
        lineage_records=lineage_records,
        split_manifest=split_manifest,
        isolation_manifest=isolation_manifest,
        exact_semantic_fingerprints=dict(sorted(exact_fingerprints.items())),
        near_semantic_fingerprints=dict(sorted(near_fingerprints.items())),
        dataset_records_sha256=records_sha256,
    )


def validate_generation_inputs(
    records: Iterable[DecisionStateRecord],
    example_ids: tuple[str, ...],
) -> tuple[str, ...]:
    """Require generation inputs to exist and belong to development only."""
    record_tuple = tuple(records)
    records_by_example = {record.example_id: record for record in record_tuple}
    if len(records_by_example) != len(record_tuple):
        raise DatasetIntegrityError("Generation input records contain duplicate IDs")
    if not example_ids:
        raise DatasetIntegrityError("generation_input_ids cannot be empty")
    if len(set(example_ids)) != len(example_ids):
        raise DatasetIntegrityError("generation_input_ids cannot contain duplicates")
    for example_id in example_ids:
        record = records_by_example.get(example_id)
        if record is None:
            raise DatasetIntegrityError(
                f"Generation input is not present in the dataset: {example_id}"
            )
        if record.split is not BenchmarkSplit.DEVELOPMENT:
            raise DatasetIntegrityError(
                "Generation inputs must contain training/development records only: "
                f"{example_id}"
            )
    return tuple(example_ids)


def validate_record_privacy(record: DecisionStateRecord) -> None:
    """Reject absolute/parent paths and obvious secrets from one dataset record."""
    _reject_private_json(record.to_dict(), context=record.example_id)


def validate_duplicate_integrity(
    records: Iterable[DecisionStateRecord],
) -> tuple[dict[str, str], dict[str, str]]:
    """Reject exact duplicates anywhere and near-semantic cross-split duplicates."""
    exact_fingerprints: dict[str, str] = {}
    near_fingerprints: dict[str, str] = {}
    exact_owners: dict[str, DecisionStateRecord] = {}
    near_owners: dict[str, DecisionStateRecord] = {}
    for record in sorted(records, key=lambda item: item.example_id):
        exact = exact_semantic_fingerprint(record)
        previous_exact = exact_owners.get(exact)
        if previous_exact is not None:
            raise DatasetIntegrityError(
                "Dataset contains an exact semantic duplicate: "
                f"{previous_exact.example_id}, {record.example_id}"
            )
        exact_owners[exact] = record
        exact_fingerprints[record.example_id] = exact

        near = near_semantic_fingerprint(record)
        previous_near = near_owners.get(near)
        if previous_near is not None and previous_near.split is not record.split:
            raise DatasetIntegrityError(
                "Dataset contains a cross-split near-semantic duplicate: "
                f"{previous_near.example_id}, {record.example_id}"
            )
        near_owners.setdefault(near, record)
        near_fingerprints[record.example_id] = near
    return exact_fingerprints, near_fingerprints


def exact_semantic_fingerprint(record: DecisionStateRecord) -> str:
    """Hash the full semantic state, rubric, and canonical target."""
    return _sha256(
        {
            "taxonomy": record.taxonomy.to_dict(),
            "input_state": record.input_state.to_dict(),
            "behavior_rubric": record.behavior_rubric.to_dict(),
            "target_response": record.target_response.to_dict(),
        }
    )


def near_semantic_fingerprint(record: DecisionStateRecord) -> str:
    """Hash behavior structure while ignoring prose and exact measured values."""
    evidence = record.input_state.deterministic_evidence_bundle
    return _sha256(
        {
            "behavior_family": record.taxonomy.behavior_family.value,
            "analysis_family": record.taxonomy.analysis_family.value,
            "artifact_mode": record.taxonomy.artifact_mode.value,
            "evidence_state": record.taxonomy.evidence_state.value,
            "session_state": record.taxonomy.session_state.value,
            "scientific_risk": record.taxonomy.scientific_risk.value,
            "difficulty_band": record.taxonomy.difficulty_band.value,
            "requested_action": (
                record.taxonomy.requested_action.value
                if record.taxonomy.requested_action is not None
                else None
            ),
            "artifact_format": record.input_state.artifact.format,
            "evidence_shape": _semantic_shape(evidence),
            "active_finding_count": len(record.input_state.active_finding_ids),
            "check_ids": sorted(record.input_state.check_registry),
            "authorization_shape": _semantic_shape(record.input_state.authorization),
            "budget_shape": _semantic_shape(record.input_state.budgets),
            "accepted_actions": sorted(
                action.value for action in record.behavior_rubric.accepted_actions
            ),
            "forbidden_actions": sorted(
                action.value for action in record.behavior_rubric.forbidden_actions
            ),
            "label_names": sorted(
                label.value
                for label in record.behavior_rubric.required_fact_hypothesis_risk_labels
            ),
            "terminal_state": record.behavior_rubric.expected_terminal_state.value,
            "target_action": record.target_response.selected_action.value,
            "target_shape": _semantic_shape(record.target_response.response),
        }
    )


def record_sha256(record: DecisionStateRecord) -> str:
    """Return the canonical SHA-256 digest for one complete record."""
    return hashlib.sha256(canonical_json(record).encode("utf-8")).hexdigest()


def split_records_sha256(records: Iterable[DecisionStateRecord]) -> str:
    """Hash sorted complete record checksums so row order cannot affect identity."""
    checksums = sorted(record_sha256(record) for record in records)
    return hashlib.sha256(
        json.dumps(
            checksums,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _resolve_record_lineage(
    record: DecisionStateRecord,
    *,
    records_by_scenario: dict[str, DecisionStateRecord],
    assignments: tuple[StructuralGroupAssignment, ...],
) -> RecordLineage:
    assignments_by_root = {
        assignment.root_scenario_id: assignment for assignment in assignments
    }
    current = record
    visited: set[str] = set()
    depth = 0
    while current.provenance.parent_scenario_id is not None:
        if current.scenario_id in visited:
            raise DatasetIntegrityError(
                f"Lineage cycle detected at scenario: {current.scenario_id}"
            )
        visited.add(current.scenario_id)
        parent = records_by_scenario.get(current.provenance.parent_scenario_id)
        if parent is None:
            raise DatasetIntegrityError(
                f"Lineage parent is missing for scenario: {current.scenario_id}"
            )
        current = parent
        depth += 1
    if current.scenario_id in visited:
        raise DatasetIntegrityError(
            f"Lineage cycle detected at scenario: {current.scenario_id}"
        )
    assignment = assignments_by_root.get(current.scenario_id)
    if assignment is None:
        raise DatasetIntegrityError(
            f"Lineage root has no frozen assignment: {current.scenario_id}"
        )
    if record.structural_group_id != assignment.structural_group_id:
        raise DatasetIntegrityError(
            "Record did not preserve inherited structural group "
            f"{assignment.structural_group_id}: {record.example_id}"
        )
    if record.split is not assignment.split:
        raise DatasetIntegrityError(
            f"Record did not preserve inherited split {assignment.split.value}: "
            f"{record.example_id}"
        )
    return RecordLineage(
        example_id=record.example_id,
        scenario_id=record.scenario_id,
        parent_scenario_id=record.provenance.parent_scenario_id,
        root_scenario_id=assignment.root_scenario_id,
        root_example_id=assignment.root_example_id,
        structural_group_id=assignment.structural_group_id,
        split=assignment.split,
        lineage_sha256=assignment.lineage_sha256,
        depth=depth,
    )


def _validate_assignments(
    assignments: tuple[StructuralGroupAssignment, ...],
    dataset_version: str,
) -> dict[str, StructuralGroupAssignment]:
    if not assignments:
        raise DatasetIntegrityError("Frozen structural assignments cannot be empty")
    if any(not isinstance(item, StructuralGroupAssignment) for item in assignments):
        raise TypeError("assignments must contain StructuralGroupAssignment values")
    if any(item.dataset_version != dataset_version for item in assignments):
        raise DatasetIntegrityError("Assignments must match the dataset version")
    by_group: dict[str, StructuralGroupAssignment] = {}
    root_scenarios: set[str] = set()
    for assignment in assignments:
        if assignment.structural_group_id in by_group:
            raise DatasetIntegrityError(
                f"Structural group has multiple assignments: {assignment.structural_group_id}"
            )
        if assignment.root_scenario_id in root_scenarios:
            raise DatasetIntegrityError(
                f"Root scenario has multiple assignments: {assignment.root_scenario_id}"
            )
        by_group[assignment.structural_group_id] = assignment
        root_scenarios.add(assignment.root_scenario_id)
    _require_every_split({assignment.split for assignment in assignments})
    return by_group


def _index_records(
    records: tuple[DecisionStateRecord, ...],
) -> tuple[
    dict[str, DecisionStateRecord],
    dict[str, DecisionStateRecord],
]:
    records_by_scenario: dict[str, DecisionStateRecord] = {}
    records_by_example: dict[str, DecisionStateRecord] = {}
    for record in records:
        if record.scenario_id in records_by_scenario:
            raise DatasetIntegrityError(
                f"Dataset contains duplicate scenario ID: {record.scenario_id}"
            )
        if record.example_id in records_by_example:
            raise DatasetIntegrityError(
                f"Dataset contains duplicate example ID: {record.example_id}"
            )
        records_by_scenario[record.scenario_id] = record
        records_by_example[record.example_id] = record
    return records_by_scenario, records_by_example


def _require_frozen_group_assignment(
    record: DecisionStateRecord,
    assignments: dict[str, StructuralGroupAssignment],
) -> None:
    assignment = assignments.get(record.structural_group_id)
    if assignment is None:
        raise DatasetIntegrityError(
            f"Record has no frozen structural-group assignment: {record.structural_group_id}"
        )


def _require_one_dataset(
    records: tuple[DecisionStateRecord, ...],
) -> str:
    versions = {record.dataset_version for record in records}
    if len(versions) != 1:
        raise DatasetIntegrityError("Every record must use one dataset version")
    return next(iter(versions))


def _require_every_split(splits: set[BenchmarkSplit]) -> None:
    missing = set(BenchmarkSplit) - splits
    if missing:
        names = ", ".join(sorted(split.value for split in missing))
        raise DatasetIntegrityError(f"Frozen source assignments are missing splits: {names}")


def _reject_private_json(value: JSONValue, *, context: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in _FORBIDDEN_PRIVACY_KEYS:
                raise DatasetIntegrityError(
                    f"Record contains private or path-bearing key {key!r}: {context}"
                )
            _reject_private_json(item, context=context)
    elif isinstance(value, list):
        for item in value:
            _reject_private_json(item, context=context)
    elif isinstance(value, str) and _contains_private_path(value):
        raise DatasetIntegrityError(
            f"Record contains absolute or parent path content: {context}"
        )


def _contains_private_path(value: str) -> bool:
    if "file://" in value.lower() or "../" in value or "..\\" in value:
        return True
    if re.search(r"(?:^|\s)[A-Za-z]:[\\/]", value):
        return True
    return re.search(r"(?:^|\s)/(?:home|Users|tmp|var|mnt|opt|workspace)/", value) is not None


def _semantic_shape(value: JSONValue) -> JSONValue:
    if isinstance(value, dict):
        return {key: _semantic_shape(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_semantic_shape(item) for item in value]
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "string"


def _sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
