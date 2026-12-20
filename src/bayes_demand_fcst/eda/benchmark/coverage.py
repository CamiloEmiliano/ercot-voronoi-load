"""Structural behavior-space coverage and holdout novelty proofs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json

from bayes_demand_fcst.eda.contracts import JsonContract

from .contracts import BenchmarkScenario, BenchmarkSplit, DifficultyBand
from .loader import BenchmarkRegistryLoad, validate_split_integrity

COVERAGE_SCHEMA_VERSION = 1


class AnalysisFamily(StrEnum):
    INVENTORY = "inventory"
    SCHEMA = "schema"
    TIME_AXIS = "time_axis"
    MISSINGNESS = "missingness"
    DISTRIBUTION = "distribution"
    CORRELATION = "correlation"
    SEASONALITY = "seasonality"
    DIURNALITY = "diurnality"
    PROVENANCE = "provenance"
    COVERAGE = "coverage"


class BenchmarkCoverageError(ValueError):
    """A registry cannot prove balanced structural coverage or holdout novelty."""


@dataclass(frozen=True, slots=True)
class BenchmarkCoveragePolicy(JsonContract):
    """Frozen minimums for structural coverage of a behavior registry."""

    policy_id: str
    minimum_scenarios_per_split: int
    require_every_difficulty_per_split: bool
    dimension_minima: dict[str, int]

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("policy_id cannot be empty")
        if self.minimum_scenarios_per_split < 1:
            raise ValueError("minimum_scenarios_per_split must be positive")
        expected_dimensions = {
            "analysis_family",
            "artifact_mode",
            "evidence_state",
            "session_state",
            "behavior_family",
            "scientific_risk",
            "requested_action",
            "difficulty",
        }
        if set(self.dimension_minima) != expected_dimensions:
            raise ValueError("dimension_minima must cover every structural dimension")
        if any(type(value) is not int or value < 1 for value in self.dimension_minima.values()):
            raise ValueError("dimension minima must be positive integers")


DEFAULT_COVERAGE_POLICY = BenchmarkCoveragePolicy(
    policy_id="adr13_structural_coverage_v1",
    minimum_scenarios_per_split=4,
    require_every_difficulty_per_split=True,
    dimension_minima={
        "analysis_family": 8,
        "artifact_mode": 5,
        "evidence_state": 5,
        "session_state": 5,
        "behavior_family": 5,
        "scientific_risk": 5,
        "requested_action": 5,
        "difficulty": 4,
    },
)


@dataclass(frozen=True, slots=True)
class BenchmarkHoldoutProof(JsonContract):
    """Explicit disjoint structural evidence for development and holdout splits."""

    registry_id: str
    split_manifest_id: str
    signature_dimensions: tuple[str, ...]
    structural_groups: dict[str, tuple[str, ...]]
    structural_signatures: dict[str, tuple[str, ...]]
    group_sets_disjoint: bool
    holdout_signatures_novel: bool
    holdout_group_count: int

    def __post_init__(self) -> None:
        split_names = {split.value for split in BenchmarkSplit}
        if not self.group_sets_disjoint or not self.holdout_signatures_novel:
            raise ValueError("holdout proof requires disjoint, novel holdout structure")
        if set(self.structural_groups) != split_names:
            raise ValueError("structural_groups must cover every split")
        if set(self.structural_signatures) != split_names:
            raise ValueError("structural_signatures must cover every split")
        if self.holdout_group_count != len(self.structural_groups[BenchmarkSplit.HOLDOUT.value]):
            raise ValueError("holdout_group_count does not match holdout groups")
        if not self.signature_dimensions:
            raise ValueError("signature_dimensions cannot be empty")


@dataclass(frozen=True, slots=True)
class BenchmarkCoverageReport(JsonContract):
    """Deterministic structural coverage and untouched holdout proof."""

    schema_version: int
    report_id: str
    benchmark_version: str
    registry_id: str
    policy_id: str
    registry_source_sha256: str
    scenario_count: int
    split_scenario_counts: dict[str, int]
    split_difficulty_counts: dict[str, dict[str, int]]
    dimension_counts: dict[str, dict[str, int]]
    structural_group_count: int
    holdout_proof: BenchmarkHoldoutProof

    def __post_init__(self) -> None:
        if self.schema_version != COVERAGE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {COVERAGE_SCHEMA_VERSION}")
        if self.scenario_count < 1 or self.structural_group_count < 1:
            raise ValueError("coverage report must include scenarios and structural groups")
        expected_id = _coverage_report_id(
            benchmark_version=self.benchmark_version,
            registry_id=self.registry_id,
            policy_id=self.policy_id,
            registry_source_sha256=self.registry_source_sha256,
            scenario_count=self.scenario_count,
            split_scenario_counts=self.split_scenario_counts,
            split_difficulty_counts=self.split_difficulty_counts,
            dimension_counts=self.dimension_counts,
            structural_group_count=self.structural_group_count,
            holdout_proof=self.holdout_proof.to_dict(),
        )
        if self.report_id != expected_id:
            raise ValueError("report_id does not match deterministic coverage inputs")
        self.to_dict()


def build_structural_coverage_report(
    registry_load: BenchmarkRegistryLoad,
    policy: BenchmarkCoveragePolicy = DEFAULT_COVERAGE_POLICY,
) -> BenchmarkCoverageReport:
    """Validate and report split-balanced structural benchmark coverage."""
    validate_split_integrity(registry_load.registry)
    scenarios = registry_load.registry.scenarios
    dimension_counts = _dimension_counts(scenarios)
    split_scenario_counts = {
        split.value: len(
            [scenario for scenario in scenarios if scenario.split is split]
        )
        for split in BenchmarkSplit
    }
    split_difficulty_counts = {
        split.value: {
            difficulty.value: len(
                [
                    scenario
                    for scenario in scenarios
                    if scenario.split is split and scenario.difficulty is difficulty
                ]
            )
            for difficulty in DifficultyBand
        }
        for split in BenchmarkSplit
    }
    _validate_policy(
        split_scenario_counts,
        split_difficulty_counts,
        dimension_counts,
        policy,
    )
    holdout_proof = _build_holdout_proof(registry_load)
    structural_group_count = len(
        {scenario.structural_group_id for scenario in scenarios}
    )
    report_inputs = {
        "benchmark_version": registry_load.registry.benchmark_version,
        "registry_id": registry_load.registry.registry_id,
        "policy_id": policy.policy_id,
        "registry_source_sha256": registry_load.split_manifest.source_sha256,
        "scenario_count": len(scenarios),
        "split_scenario_counts": split_scenario_counts,
        "split_difficulty_counts": split_difficulty_counts,
        "dimension_counts": dimension_counts,
        "structural_group_count": structural_group_count,
        "holdout_proof": holdout_proof.to_dict(),
    }
    return BenchmarkCoverageReport(
        schema_version=COVERAGE_SCHEMA_VERSION,
        report_id=_coverage_report_id(**report_inputs),
        **{key: value for key, value in report_inputs.items() if key != "holdout_proof"},
        holdout_proof=holdout_proof,
    )


def structural_signature(scenario: BenchmarkScenario) -> str:
    """Hash the explicit structural labels that define holdout membership."""
    analysis_family = _analysis_family(scenario)
    payload = {
        "analysis_family": analysis_family.value,
        "behavior_family": scenario.behavior_family.value,
        "artifact_mode": scenario.artifact_mode.value,
        "evidence_state": scenario.evidence_state.value,
        "session_state": scenario.session_state.value,
        "scientific_risks": sorted(risk.value for risk in scenario.scientific_risks),
        "requested_action": scenario.requested_action.value,
        "terminal_states": sorted(
            state.value for state in scenario.rubric.expected_terminal_states
        ),
        "difficulty": scenario.difficulty.value,
        "available_checks": sorted(scenario.available_checks),
    }
    return _hash_payload(payload)


def _build_holdout_proof(registry_load: BenchmarkRegistryLoad) -> BenchmarkHoldoutProof:
    groups: dict[str, tuple[str, ...]] = {}
    signatures: dict[str, tuple[str, ...]] = {}
    for split in BenchmarkSplit:
        split_scenarios = tuple(
            scenario
            for scenario in registry_load.registry.scenarios
            if scenario.split is split
        )
        groups[split.value] = tuple(
            sorted({scenario.structural_group_id for scenario in split_scenarios})
        )
        signatures[split.value] = tuple(
            sorted(structural_signature(scenario) for scenario in split_scenarios)
        )

    group_sets = tuple(set(values) for values in groups.values())
    groups_disjoint = all(
        not group_sets[left] & group_sets[right]
        for left in range(len(group_sets))
        for right in range(left + 1, len(group_sets))
    )
    development_and_validation = set(signatures[BenchmarkSplit.DEVELOPMENT.value]) | set(
        signatures[BenchmarkSplit.VALIDATION.value]
    )
    holdout_signatures = set(signatures[BenchmarkSplit.HOLDOUT.value])
    holdout_novel = holdout_signatures.isdisjoint(development_and_validation)
    if not groups_disjoint:
        raise BenchmarkCoverageError("Structural groups overlap across benchmark splits")
    if not holdout_novel:
        raise BenchmarkCoverageError(
            "Holdout scenarios repeat a development or validation structural signature"
        )

    return BenchmarkHoldoutProof(
        registry_id=registry_load.registry.registry_id,
        split_manifest_id=registry_load.split_manifest.manifest_id,
        signature_dimensions=(
            "analysis_family",
            "behavior_family",
            "artifact_mode",
            "evidence_state",
            "session_state",
            "scientific_risks",
            "requested_action",
            "terminal_states",
            "difficulty",
            "available_checks",
        ),
        structural_groups=groups,
        structural_signatures=signatures,
        group_sets_disjoint=groups_disjoint,
        holdout_signatures_novel=holdout_novel,
        holdout_group_count=len(groups[BenchmarkSplit.HOLDOUT.value]),
    )


def _validate_policy(
    split_counts: dict[str, int],
    split_difficulty_counts: dict[str, dict[str, int]],
    dimension_counts: dict[str, dict[str, int]],
    policy: BenchmarkCoveragePolicy,
) -> None:
    for split, count in split_counts.items():
        if count < policy.minimum_scenarios_per_split:
            raise BenchmarkCoverageError(
                f"Split {split} has {count} scenarios; minimum is {policy.minimum_scenarios_per_split}"
            )
        if policy.require_every_difficulty_per_split:
            missing = sorted(
                difficulty
                for difficulty, amount in split_difficulty_counts[split].items()
                if amount == 0
            )
            if missing:
                raise BenchmarkCoverageError(
                    f"Split {split} lacks difficulty band: {missing[0]}"
                )
    for dimension, minimum in policy.dimension_minima.items():
        actual = len(dimension_counts[dimension])
        if actual < minimum:
            raise BenchmarkCoverageError(
                f"Dimension {dimension} covers {actual} values; minimum is {minimum}"
            )


def _dimension_counts(
    scenarios: tuple[BenchmarkScenario, ...],
) -> dict[str, dict[str, int]]:
    values: dict[str, list[str]] = {
        "analysis_family": [_analysis_family(scenario).value for scenario in scenarios],
        "artifact_mode": [scenario.artifact_mode.value for scenario in scenarios],
        "evidence_state": [scenario.evidence_state.value for scenario in scenarios],
        "session_state": [scenario.session_state.value for scenario in scenarios],
        "behavior_family": [scenario.behavior_family.value for scenario in scenarios],
        "scientific_risk": [
            risk.value for scenario in scenarios for risk in scenario.scientific_risks
        ],
        "requested_action": [scenario.requested_action.value for scenario in scenarios],
        "difficulty": [scenario.difficulty.value for scenario in scenarios],
    }
    return {
        dimension: {
            value: labels.count(value)
            for value in sorted(set(labels))
        }
        for dimension, labels in values.items()
    }


def _analysis_family(scenario: BenchmarkScenario) -> AnalysisFamily:
    value = scenario.input_evidence.get("analysis_family")
    if not isinstance(value, str):
        raise BenchmarkCoverageError(
            f"Scenario {scenario.scenario_id} lacks input_evidence.analysis_family"
        )
    try:
        return AnalysisFamily(value)
    except ValueError as error:
        raise BenchmarkCoverageError(
            f"Scenario {scenario.scenario_id} has unsupported analysis_family: {value}"
        ) from error


def _coverage_report_id(**payload: object) -> str:
    return f"coverage_report_{_hash_payload(payload)}"


def _hash_payload(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
