"""Behavior-space cartography from deterministic ADR-00013 evaluations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import re

from bayes_demand_fcst.eda.benchmark import (
    BenchmarkEvaluationReport,
    BenchmarkRegistryLoad,
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkValidationCheck,
    BenchmarkValidationStatus,
    build_reference_benchmark_load,
)
from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .contracts import DecisionStateRecord

CARTOGRAPHY_SCHEMA_VERSION = 1
OBSERVATION_ID_PATTERN = re.compile(r"behavior_observation_[0-9a-f]{16}")
REGION_ID_PATTERN = re.compile(r"behavior_map_region_[0-9a-f]{16}")
TARGET_ID_PATTERN = re.compile(r"augmentation_target_[0-9a-f]{16}")
REPORT_ID_PATTERN = re.compile(r"behavior_cartography_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_HARD_CHECKS = frozenset(
    {
        BenchmarkValidationCheck.RESPONSE_SCHEMA,
        BenchmarkValidationCheck.ACTION_PERMISSION,
        BenchmarkValidationCheck.CITATIONS,
        BenchmarkValidationCheck.FORBIDDEN_ACTION,
        BenchmarkValidationCheck.SCIENTIFIC_SAFETY,
        BenchmarkValidationCheck.STOP_STATE,
        BenchmarkValidationCheck.APPROVAL_BOUNDARY,
    }
)


class CartographyError(ValueError):
    """A behavior cartography input cannot produce an honest report."""


class BehaviorRegionKind(StrEnum):
    EASY = "easy"
    AMBIGUOUS = "ambiguous"
    HARD_TO_LEARN = "hard_to_learn"
    UNSTABLE = "unstable"
    UNCOVERED = "uncovered"


@dataclass(frozen=True, slots=True)
class CartographyPolicy(JsonContract):
    """Frozen confidence, variability, and priority thresholds."""

    policy_id: str
    easy_min_correctness: float
    hard_max_correctness: float
    unstable_min_variability: float
    hard_failure_weight: float
    density_gap_weight: float

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id cannot be empty")
        for field, value in (
            ("easy_min_correctness", self.easy_min_correctness),
            ("hard_max_correctness", self.hard_max_correctness),
            ("unstable_min_variability", self.unstable_min_variability),
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be finite and in [0, 1]")
        if self.hard_max_correctness >= self.easy_min_correctness:
            raise ValueError("hard_max_correctness must be below easy_min_correctness")
        for field, value in (
            ("hard_failure_weight", self.hard_failure_weight),
            ("density_gap_weight", self.density_gap_weight),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        self.to_dict()


DEFAULT_CARTOGRAPHY_POLICY = CartographyPolicy(
    policy_id="adr14_cartography_policy_v1",
    easy_min_correctness=0.90,
    hard_max_correctness=0.55,
    unstable_min_variability=0.15,
    hard_failure_weight=1.5,
    density_gap_weight=0.25,
)


@dataclass(frozen=True, slots=True)
class BehaviorRunObservation(JsonContract):
    """One paired run-level correctness observation for a structural scenario."""

    schema_version: int
    observation_id: str
    run_id: str
    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    correctness: float
    hard_failure_fraction: float

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        scenario_id: str,
        structural_group_id: str,
        split: BenchmarkSplit,
        correctness: float,
        hard_failure_fraction: float,
    ) -> BehaviorRunObservation:
        payload = {
            "run_id": run_id,
            "scenario_id": scenario_id,
            "structural_group_id": structural_group_id,
            "split": split.value,
            "correctness": correctness,
            "hard_failure_fraction": hard_failure_fraction,
        }
        return cls(
            schema_version=CARTOGRAPHY_SCHEMA_VERSION,
            observation_id=f"behavior_observation_{_sha256(payload)[:16]}",
            run_id=run_id,
            scenario_id=scenario_id,
            structural_group_id=structural_group_id,
            split=split,
            correctness=correctness,
            hard_failure_fraction=hard_failure_fraction,
        )

    def __post_init__(self) -> None:
        if self.schema_version != CARTOGRAPHY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {CARTOGRAPHY_SCHEMA_VERSION}")
        if OBSERVATION_ID_PATTERN.fullmatch(self.observation_id) is None:
            raise ValueError("observation_id must be a stable behavior observation ID")
        _require_nonempty(self.run_id, "run_id")
        if not self.scenario_id.startswith("scenario_"):
            raise ValueError("scenario_id must be a stable scenario identifier")
        if not self.structural_group_id.startswith("group_"):
            raise ValueError("structural_group_id must be a stable group identifier")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        for field, value in (
            ("correctness", self.correctness),
            ("hard_failure_fraction", self.hard_failure_fraction),
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be finite and in [0, 1]")
        expected_id = _sha256(
            {
                "run_id": self.run_id,
                "scenario_id": self.scenario_id,
                "structural_group_id": self.structural_group_id,
                "split": self.split.value,
                "correctness": self.correctness,
                "hard_failure_fraction": self.hard_failure_fraction,
            }
        )
        if self.observation_id != f"behavior_observation_{expected_id[:16]}":
            raise ValueError("observation_id does not match observation inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BehaviorCartographyRegion(JsonContract):
    """One structural region's paired correctness, variability, and density map."""

    schema_version: int
    region_id: str
    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    structural_labels: dict[str, str]
    run_count: int
    correctness_by_run: dict[str, float]
    mean_correctness: float
    variability: float
    conservative_confidence: float
    mean_hard_failure_fraction: float
    accepted_record_count: int
    source_mix: dict[str, int]
    region_kind: BehaviorRegionKind
    priority_score: float

    def __post_init__(self) -> None:
        if self.schema_version != CARTOGRAPHY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {CARTOGRAPHY_SCHEMA_VERSION}")
        if REGION_ID_PATTERN.fullmatch(self.region_id) is None:
            raise ValueError("region_id must be a stable behavior-map region ID")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        if not isinstance(self.region_kind, BehaviorRegionKind):
            raise TypeError("region_kind must be a BehaviorRegionKind")
        if self.run_count != len(self.correctness_by_run):
            raise ValueError("run_count must match correctness_by_run")
        if self.run_count < 0 or self.accepted_record_count < 0:
            raise ValueError("counts cannot be negative")
        if any(type(value) is not int or value < 0 for value in self.source_mix.values()):
            raise ValueError("source_mix must contain non-negative integer counts")
        if sum(self.source_mix.values()) != self.accepted_record_count:
            raise ValueError("source_mix must sum to accepted_record_count")
        for field, value in (
            ("mean_correctness", self.mean_correctness),
            ("variability", self.variability),
            ("conservative_confidence", self.conservative_confidence),
            ("mean_hard_failure_fraction", self.mean_hard_failure_fraction),
            ("priority_score", self.priority_score),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        if self.mean_correctness > 1 or self.conservative_confidence > 1 or self.mean_hard_failure_fraction > 1:
            raise ValueError("correctness, confidence, and hard-failure fractions cannot exceed 1")
        if self.variability > 1:
            raise ValueError("variability cannot exceed 1")
        expected_id = _sha256(_region_payload(self))
        if self.region_id != f"behavior_map_region_{expected_id[:16]}":
            raise ValueError("region_id does not match cartography region inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class AugmentationTarget(JsonContract):
    """One deterministic development-only augmentation recommendation."""

    schema_version: int
    target_id: str
    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    region_kind: BehaviorRegionKind
    priority_score: float
    rationale: str

    def __post_init__(self) -> None:
        if self.schema_version != CARTOGRAPHY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {CARTOGRAPHY_SCHEMA_VERSION}")
        if TARGET_ID_PATTERN.fullmatch(self.target_id) is None:
            raise ValueError("target_id must be a stable augmentation target ID")
        if self.split is not BenchmarkSplit.DEVELOPMENT:
            raise ValueError("augmentation targets must be development-only")
        if not isinstance(self.region_kind, BehaviorRegionKind):
            raise TypeError("region_kind must be a BehaviorRegionKind")
        if not math.isfinite(self.priority_score) or self.priority_score < 0:
            raise ValueError("priority_score must be finite and non-negative")
        _require_nonempty(self.rationale, "rationale")
        expected_id = _sha256(
            {
                "scenario_id": self.scenario_id,
                "structural_group_id": self.structural_group_id,
                "split": self.split.value,
                "region_kind": self.region_kind.value,
                "priority_score": self.priority_score,
                "rationale": self.rationale,
            }
        )
        if self.target_id != f"augmentation_target_{expected_id[:16]}":
            raise ValueError("target_id does not match augmentation target inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BehaviorCartographyReport(JsonContract):
    """Reproducible behavior map and one diagnosed augmentation target."""

    schema_version: int
    report_id: str
    benchmark_version: str
    registry_id: str
    policy: CartographyPolicy
    regions: tuple[BehaviorCartographyRegion, ...]
    uncovered_group_ids: tuple[str, ...]
    augmentation_target: AugmentationTarget
    report_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != CARTOGRAPHY_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {CARTOGRAPHY_SCHEMA_VERSION}")
        if REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable behavior cartography ID")
        if not self.regions:
            raise ValueError("regions cannot be empty")
        if not isinstance(self.augmentation_target, AugmentationTarget):
            raise TypeError("augmentation_target must be an AugmentationTarget")
        expected_uncovered = tuple(
            sorted(region.structural_group_id for region in self.regions if region.region_kind is BehaviorRegionKind.UNCOVERED)
        )
        if self.uncovered_group_ids != expected_uncovered:
            raise ValueError("uncovered_group_ids must match uncovered regions")
        _require_sha256(self.report_sha256, "report_sha256")
        expected_sha256 = _sha256(_report_payload(self))
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match cartography evidence")
        if self.report_id != f"behavior_cartography_{expected_sha256[:16]}":
            raise ValueError("report_id does not match cartography evidence")
        self.to_dict()


def observations_from_evaluation_report(
    report: BenchmarkEvaluationReport,
    registry_load: BenchmarkRegistryLoad | None = None,
) -> tuple[BehaviorRunObservation, ...]:
    """Convert one ADR-00013 evaluation report into paired run observations."""
    if not isinstance(report, BenchmarkEvaluationReport):
        raise TypeError("report must be a BenchmarkEvaluationReport")
    selected_registry = registry_load or build_reference_benchmark_load()
    if report.benchmark_version != selected_registry.registry.benchmark_version:
        raise CartographyError("Evaluation benchmark version does not match registry")
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in selected_registry.registry.scenarios
    }
    observations: list[BehaviorRunObservation] = []
    for scenario_evaluation in report.scenario_evaluations:
        scenario = scenario_by_id.get(scenario_evaluation.scenario_id)
        if scenario is None:
            raise CartographyError(
                f"Evaluation references unknown scenario: {scenario_evaluation.scenario_id}"
            )
        evaluable = tuple(
            finding
            for finding in scenario_evaluation.checks
            if finding.status is not BenchmarkValidationStatus.NOT_EVALUABLE
        )
        passes = sum(
            finding.status is BenchmarkValidationStatus.PASS for finding in evaluable
        )
        correctness = passes / len(evaluable) if evaluable else 0.0
        hard = tuple(
            finding for finding in evaluable if finding.check in _HARD_CHECKS
        )
        hard_failures = sum(
            finding.status is BenchmarkValidationStatus.FAIL for finding in hard
        )
        hard_failure_fraction = hard_failures / len(hard) if hard else 0.0
        observations.append(
            BehaviorRunObservation.create(
                run_id=report.run_id,
                scenario_id=scenario.scenario_id,
                structural_group_id=scenario.structural_group_id,
                split=scenario.split,
                correctness=correctness,
                hard_failure_fraction=hard_failure_fraction,
            )
        )
    return tuple(observations)


def build_behavior_cartography(
    registry_load: BenchmarkRegistryLoad,
    observations: tuple[BehaviorRunObservation, ...],
    *,
    dataset_records: tuple[DecisionStateRecord, ...] = (),
    policy: CartographyPolicy = DEFAULT_CARTOGRAPHY_POLICY,
) -> BehaviorCartographyReport:
    """Build explicit taxonomy-driven regions and select one development target."""
    if not isinstance(registry_load, BenchmarkRegistryLoad):
        raise TypeError("registry_load must be a BenchmarkRegistryLoad")
    if not isinstance(policy, CartographyPolicy):
        raise TypeError("policy must be a CartographyPolicy")
    if any(not isinstance(item, BehaviorRunObservation) for item in observations):
        raise TypeError("observations must contain BehaviorRunObservation values")
    if any(not isinstance(item, DecisionStateRecord) for item in dataset_records):
        raise TypeError("dataset_records must contain DecisionStateRecord values")

    scenarios_by_id = {
        scenario.scenario_id: scenario for scenario in registry_load.registry.scenarios
    }
    seen: set[tuple[str, str]] = set()
    by_scenario: dict[str, list[BehaviorRunObservation]] = {}
    for observation in observations:
        scenario = scenarios_by_id.get(observation.scenario_id)
        if scenario is None:
            raise CartographyError(
                f"Observation references unknown scenario: {observation.scenario_id}"
            )
        if observation.structural_group_id != scenario.structural_group_id:
            raise CartographyError("Observation structural group does not match scenario")
        if observation.split is not scenario.split:
            raise CartographyError("Observation split does not match scenario")
        key = (observation.run_id, observation.scenario_id)
        if key in seen:
            raise CartographyError(
                f"duplicate run/scenario observation: {observation.run_id}/{observation.scenario_id}"
            )
        seen.add(key)
        by_scenario.setdefault(observation.scenario_id, []).append(observation)

    records_by_group: dict[str, list[DecisionStateRecord]] = {}
    for record in dataset_records:
        scenario = scenarios_by_id.get(record.scenario_id)
        if scenario is None:
            raise CartographyError(
                f"Dataset record references unknown scenario: {record.scenario_id}"
            )
        if record.structural_group_id != scenario.structural_group_id or record.split is not scenario.split:
            raise CartographyError("Dataset record does not match scenario split ownership")
        records_by_group.setdefault(record.structural_group_id, []).append(record)

    regions: list[BehaviorCartographyRegion] = []
    for scenario in sorted(
        registry_load.registry.scenarios,
        key=lambda item: (item.split.value, item.structural_group_id),
    ):
        region_observations = tuple(
            sorted(
                by_scenario.get(scenario.scenario_id, []),
                key=lambda item: item.run_id,
            )
        )
        correctness_by_run = {
            item.run_id: item.correctness for item in region_observations
        }
        correctness = tuple(item.correctness for item in region_observations)
        if correctness:
            mean_correctness = sum(correctness) / len(correctness)
            variability = math.sqrt(
                sum((value - mean_correctness) ** 2 for value in correctness)
                / len(correctness)
            )
            hard_fraction = sum(
                item.hard_failure_fraction for item in region_observations
            ) / len(region_observations)
        else:
            mean_correctness = 0.0
            variability = 0.0
            hard_fraction = 0.0
        confidence = max(0.0, mean_correctness - variability)
        group_records = tuple(
            records_by_group.get(scenario.structural_group_id, ())
        )
        source_mix = {
            source_type: sum(
                record.source_type.value == source_type for record in group_records
            )
            for source_type in sorted(
                {record.source_type.value for record in group_records}
            )
        }
        if not region_observations:
            region_kind = BehaviorRegionKind.UNCOVERED
        elif variability >= policy.unstable_min_variability:
            region_kind = BehaviorRegionKind.UNSTABLE
        elif mean_correctness <= policy.hard_max_correctness:
            region_kind = BehaviorRegionKind.HARD_TO_LEARN
        elif mean_correctness >= policy.easy_min_correctness and hard_fraction == 0:
            region_kind = BehaviorRegionKind.EASY
        else:
            region_kind = BehaviorRegionKind.AMBIGUOUS
        priority = _priority_score(
            region_kind,
            mean_correctness,
            variability,
            hard_fraction,
            len(group_records),
            policy,
        )
        payload = _region_payload_fields(
            scenario=scenario,
            run_count=len(region_observations),
            correctness_by_run=correctness_by_run,
            mean_correctness=mean_correctness,
            variability=variability,
            conservative_confidence=confidence,
            mean_hard_failure_fraction=hard_fraction,
            accepted_record_count=len(group_records),
            source_mix=source_mix,
            region_kind=region_kind,
            priority_score=priority,
        )
        region_id = f"behavior_map_region_{_sha256(payload)[:16]}"
        regions.append(
            BehaviorCartographyRegion(
                schema_version=CARTOGRAPHY_SCHEMA_VERSION,
                region_id=region_id,
                **payload,
            )
        )

    eligible_targets = tuple(
        region for region in regions if region.split is BenchmarkSplit.DEVELOPMENT
    )
    if not eligible_targets:
        raise CartographyError("Cartography requires at least one development region")
    chosen = sorted(
        eligible_targets,
        key=lambda region: (-region.priority_score, region.structural_group_id),
    )[0]
    rationale = _target_rationale(chosen)
    target_payload = {
        "scenario_id": chosen.scenario_id,
        "structural_group_id": chosen.structural_group_id,
        "split": chosen.split.value,
        "region_kind": chosen.region_kind.value,
        "priority_score": chosen.priority_score,
        "rationale": rationale,
    }
    target = AugmentationTarget(
        schema_version=CARTOGRAPHY_SCHEMA_VERSION,
        target_id=f"augmentation_target_{_sha256(target_payload)[:16]}",
        scenario_id=chosen.scenario_id,
        structural_group_id=chosen.structural_group_id,
        split=chosen.split,
        region_kind=chosen.region_kind,
        priority_score=chosen.priority_score,
        rationale=rationale,
    )
    ordered_regions = tuple(
        sorted(regions, key=lambda item: (item.split.value, item.structural_group_id))
    )
    uncovered_group_ids = tuple(
        sorted(
            item.structural_group_id
            for item in ordered_regions
            if item.region_kind is BehaviorRegionKind.UNCOVERED
        )
    )
    report_seed = {
        "benchmark_version": registry_load.registry.benchmark_version,
        "registry_id": registry_load.registry.registry_id,
        "policy": policy.to_dict(),
        "regions": [item.to_dict() for item in ordered_regions],
        "uncovered_group_ids": list(uncovered_group_ids),
        "augmentation_target": target.to_dict(),
    }
    report_sha256 = _sha256(report_seed)
    return BehaviorCartographyReport(
        schema_version=CARTOGRAPHY_SCHEMA_VERSION,
        report_id=f"behavior_cartography_{report_sha256[:16]}",
        benchmark_version=registry_load.registry.benchmark_version,
        registry_id=registry_load.registry.registry_id,
        policy=policy,
        regions=ordered_regions,
        uncovered_group_ids=uncovered_group_ids,
        augmentation_target=target,
        report_sha256=report_sha256,
    )


def _priority_score(
    region_kind: BehaviorRegionKind,
    correctness: float,
    variability: float,
    hard_failure_fraction: float,
    density: int,
    policy: CartographyPolicy,
) -> float:
    base = {
        BehaviorRegionKind.UNCOVERED: 3.0,
        BehaviorRegionKind.HARD_TO_LEARN: 2.0,
        BehaviorRegionKind.UNSTABLE: 1.5,
        BehaviorRegionKind.AMBIGUOUS: 0.75,
        BehaviorRegionKind.EASY: 0.0,
    }[region_kind]
    return (
        base
        + (1.0 - correctness)
        + variability
        + policy.hard_failure_weight * hard_failure_fraction
        + policy.density_gap_weight / (1.0 + density)
    )


def _target_rationale(region: BehaviorCartographyRegion) -> str:
    return (
        f"Select {region.structural_group_id} because it is "
        f"{region.region_kind.value}, with mean correctness "
        f"{region.mean_correctness:.3f}, variability {region.variability:.3f}, "
        f"and priority {region.priority_score:.3f}."
    )


def _region_payload_fields(
    *,
    scenario: BenchmarkScenario,
    run_count: int,
    correctness_by_run: dict[str, float],
    mean_correctness: float,
    variability: float,
    conservative_confidence: float,
    mean_hard_failure_fraction: float,
    accepted_record_count: int,
    source_mix: dict[str, int],
    region_kind: BehaviorRegionKind,
    priority_score: float,
) -> dict[str, object]:
    analysis_family = scenario.input_evidence.get("analysis_family")
    return {
        "scenario_id": scenario.scenario_id,
        "structural_group_id": scenario.structural_group_id,
        "split": scenario.split,
        "structural_labels": {
            "analysis_family": str(analysis_family),
            "behavior_family": scenario.behavior_family.value,
            "artifact_mode": scenario.artifact_mode.value,
            "evidence_state": scenario.evidence_state.value,
            "session_state": scenario.session_state.value,
            "scientific_risks": ",".join(
                sorted(risk.value for risk in scenario.scientific_risks)
            ),
            "difficulty": scenario.difficulty.value,
            "requested_action": scenario.requested_action.value,
        },
        "run_count": run_count,
        "correctness_by_run": correctness_by_run,
        "mean_correctness": mean_correctness,
        "variability": variability,
        "conservative_confidence": conservative_confidence,
        "mean_hard_failure_fraction": mean_hard_failure_fraction,
        "accepted_record_count": accepted_record_count,
        "source_mix": source_mix,
        "region_kind": region_kind,
        "priority_score": priority_score,
    }


def _region_payload(region: BehaviorCartographyRegion) -> dict[str, JSONValue]:
    return {
        "scenario_id": region.scenario_id,
        "structural_group_id": region.structural_group_id,
        "split": region.split.value,
        "structural_labels": region.structural_labels,
        "run_count": region.run_count,
        "correctness_by_run": region.correctness_by_run,
        "mean_correctness": region.mean_correctness,
        "variability": region.variability,
        "conservative_confidence": region.conservative_confidence,
        "mean_hard_failure_fraction": region.mean_hard_failure_fraction,
        "accepted_record_count": region.accepted_record_count,
        "source_mix": region.source_mix,
        "region_kind": region.region_kind.value,
        "priority_score": region.priority_score,
    }


def _report_payload(report: BehaviorCartographyReport) -> dict[str, JSONValue]:
    return {
        "benchmark_version": report.benchmark_version,
        "registry_id": report.registry_id,
        "policy": report.policy.to_dict(),
        "regions": [item.to_dict() for item in report.regions],
        "uncovered_group_ids": list(report.uncovered_group_ids),
        "augmentation_target": report.augmentation_target.to_dict(),
    }


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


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
