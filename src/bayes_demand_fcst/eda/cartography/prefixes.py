"""Nested training prefixes and contamination-contained learning curves."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import random
import re
from typing import Iterable

from bayes_demand_fcst.eda.benchmark import BenchmarkSplit
from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .cartography import BehaviorRunObservation
from .contracts import EXAMPLE_ID_PATTERN, SHA256_PATTERN, SourceType

PREFIX_SCHEMA_VERSION = 1
PREFIX_ID_PATTERN = re.compile(r"training_prefix_[0-9a-f]{16}")
COMPARISON_ID_PATTERN = re.compile(r"prefix_comparison_[0-9a-f]{16}")
CHECKPOINT_ID_PATTERN = re.compile(r"prefix_checkpoint_[0-9a-f]{16}")
LEARNING_REPORT_ID_PATTERN = re.compile(r"learning_curve_[0-9a-f]{16}")
POLICY_ID_PATTERN = re.compile(r"prefix_policy_[0-9a-f]{16}")
SCENARIO_ID_PATTERN = re.compile(r"scenario_[0-9a-f]{16}")
GROUP_ID_PATTERN = re.compile(r"group_[a-z0-9][a-z0-9_-]{0,63}")


class PrefixCurveError(ValueError):
    """A prefix or paired learning-curve input violates contamination policy."""


class StopSelectionReason(StrEnum):
    NO_MATERIAL_IMPROVEMENT = "no_material_improvement"
    HARD_NON_REGRESSION = "hard_non_regression"
    ALL_PREFIXES_EVALUATED = "all_prefixes_evaluated"


@dataclass(frozen=True, slots=True)
class DatasetPrefixSelectionPolicy(JsonContract):
    """Frozen material-gain, uncertainty, and hard-gate selection rules."""

    schema_version: int
    policy_id: str
    policy_version: str
    minimum_material_improvement: float
    maximum_hard_failure_regression: float
    bootstrap_samples: int
    bootstrap_seed: int
    confidence_level: float

    @classmethod
    def create(
        cls,
        *,
        policy_version: str,
        minimum_material_improvement: float,
        maximum_hard_failure_regression: float,
        bootstrap_samples: int,
        bootstrap_seed: int,
        confidence_level: float,
    ) -> DatasetPrefixSelectionPolicy:
        payload = {
            "policy_version": policy_version,
            "minimum_material_improvement": minimum_material_improvement,
            "maximum_hard_failure_regression": maximum_hard_failure_regression,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": bootstrap_seed,
            "confidence_level": confidence_level,
        }
        return cls(
            schema_version=PREFIX_SCHEMA_VERSION,
            policy_id=f"prefix_policy_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != PREFIX_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PREFIX_SCHEMA_VERSION}")
        if POLICY_ID_PATTERN.fullmatch(self.policy_id) is None:
            raise ValueError("policy_id must be a stable prefix policy ID")
        _require_nonempty(self.policy_version, "policy_version")
        if not math.isfinite(self.minimum_material_improvement) or self.minimum_material_improvement < 0:
            raise ValueError("minimum_material_improvement must be finite and non-negative")
        if not math.isfinite(self.maximum_hard_failure_regression) or self.maximum_hard_failure_regression < 0:
            raise ValueError("maximum_hard_failure_regression must be finite and non-negative")
        if type(self.bootstrap_samples) is not int or self.bootstrap_samples < 1:
            raise ValueError("bootstrap_samples must be a positive integer")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed < 0:
            raise ValueError("bootstrap_seed must be a non-negative integer")
        if not math.isfinite(self.confidence_level) or not 0.5 <= self.confidence_level < 1:
            raise ValueError("confidence_level must be finite and in [0.5, 1)")
        expected_id = _sha256(
            {
                "policy_version": self.policy_version,
                "minimum_material_improvement": self.minimum_material_improvement,
                "maximum_hard_failure_regression": self.maximum_hard_failure_regression,
                "bootstrap_samples": self.bootstrap_samples,
                "bootstrap_seed": self.bootstrap_seed,
                "confidence_level": self.confidence_level,
            }
        )
        if self.policy_id != f"prefix_policy_{expected_id[:16]}":
            raise ValueError("policy_id does not match prefix policy inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class TrainingPrefixMember(JsonContract):
    """Immutable identity and hash for one training/development record."""

    example_id: str
    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    record_sha256: str
    source_type: SourceType

    @classmethod
    def create(
        cls,
        *,
        example_id: str,
        scenario_id: str,
        structural_group_id: str,
        split: BenchmarkSplit,
        record_sha256: str,
        source_type: SourceType | str,
    ) -> TrainingPrefixMember:
        normalized_source = (
            source_type
            if isinstance(source_type, SourceType)
            else SourceType(source_type)
        )
        return cls(
            example_id=example_id,
            scenario_id=scenario_id,
            structural_group_id=structural_group_id,
            split=split,
            record_sha256=record_sha256,
            source_type=normalized_source,
        )

    def __post_init__(self) -> None:
        if EXAMPLE_ID_PATTERN.fullmatch(self.example_id) is None:
            raise ValueError("example_id must be a stable decision example ID")
        if SCENARIO_ID_PATTERN.fullmatch(self.scenario_id) is None:
            raise ValueError("scenario_id must be a stable scenario ID")
        if GROUP_ID_PATTERN.fullmatch(self.structural_group_id) is None:
            raise ValueError("structural_group_id must be a stable group ID")
        if self.split is not BenchmarkSplit.DEVELOPMENT:
            raise ValueError("training prefix members must be development records only")
        _require_sha256(self.record_sha256, "record_sha256")
        if not isinstance(self.source_type, SourceType):
            raise TypeError("source_type must be a SourceType")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class NestedTrainingPrefix(JsonContract):
    """One immutable training-only prefix and its exact addition manifest."""

    schema_version: int
    prefix_id: str
    dataset_version: str
    prefix_version: str
    parent_prefix_id: str | None
    parent_dataset_sha256: str | None
    seed: int
    members: tuple[TrainingPrefixMember, ...]
    member_ids: tuple[str, ...]
    added_member_ids: tuple[str, ...]
    structural_group_ids: tuple[str, ...]
    member_count: int
    added_member_count: int
    dataset_sha256: str
    holdout_exposure_count: int

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        prefix_version: str,
        added_members: tuple[TrainingPrefixMember, ...],
        parent: NestedTrainingPrefix | None,
        seed: int,
    ) -> NestedTrainingPrefix:
        if parent is not None and not isinstance(parent, NestedTrainingPrefix):
            raise TypeError("parent must be a NestedTrainingPrefix")
        if not added_members:
            raise ValueError("added_members cannot be empty")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if len({member.example_id for member in added_members}) != len(added_members):
            raise PrefixCurveError("added_members contains duplicate example IDs")
        parent_members = parent.members if parent is not None else ()
        if parent is not None and set(member.example_id for member in added_members) & set(parent.member_ids):
            raise PrefixCurveError("nested prefix additions cannot duplicate parent members")
        members = tuple(sorted(parent_members + added_members, key=lambda item: item.example_id))
        member_ids = tuple(member.example_id for member in members)
        added_member_ids = tuple(sorted(member.example_id for member in added_members))
        structural_group_ids = tuple(sorted({member.structural_group_id for member in members}))
        dataset_sha256 = _sha256({
            "members": [member.to_dict() for member in members],
        })
        payload = {
            "dataset_version": dataset_version,
            "prefix_version": prefix_version,
            "parent_prefix_id": parent.prefix_id if parent is not None else None,
            "parent_dataset_sha256": parent.dataset_sha256 if parent is not None else None,
            "seed": seed,
            "member_ids": list(member_ids),
            "added_member_ids": list(added_member_ids),
            "structural_group_ids": list(structural_group_ids),
            "dataset_sha256": dataset_sha256,
            "holdout_exposure_count": 0,
        }
        return cls(
            schema_version=PREFIX_SCHEMA_VERSION,
            prefix_id=f"training_prefix_{_sha256(payload)[:16]}",
            dataset_version=dataset_version,
            prefix_version=prefix_version,
            parent_prefix_id=parent.prefix_id if parent is not None else None,
            parent_dataset_sha256=parent.dataset_sha256 if parent is not None else None,
            seed=seed,
            members=members,
            member_ids=member_ids,
            added_member_ids=added_member_ids,
            structural_group_ids=structural_group_ids,
            member_count=len(members),
            added_member_count=len(added_members),
            dataset_sha256=dataset_sha256,
            holdout_exposure_count=0,
        )

    def __post_init__(self) -> None:
        if self.schema_version != PREFIX_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PREFIX_SCHEMA_VERSION}")
        if PREFIX_ID_PATTERN.fullmatch(self.prefix_id) is None:
            raise ValueError("prefix_id must be a stable training prefix ID")
        _require_nonempty(self.dataset_version, "dataset_version")
        _require_nonempty(self.prefix_version, "prefix_version")
        if self.parent_prefix_id is None and self.parent_dataset_sha256 is not None:
            raise ValueError("root prefix cannot contain a parent dataset hash")
        if self.parent_prefix_id is not None and (
            PREFIX_ID_PATTERN.fullmatch(self.parent_prefix_id) is None
            or not isinstance(self.parent_dataset_sha256, str)
            or SHA256_PATTERN.fullmatch(self.parent_dataset_sha256) is None
        ):
            raise ValueError("non-root prefix requires valid parent identity")
        if not self.members or tuple(member.example_id for member in self.members) != self.member_ids:
            raise ValueError("members and member_ids must match sorted order")
        if len(set(self.member_ids)) != len(self.member_ids):
            raise ValueError("member_ids cannot contain duplicates")
        if any(member.split is not BenchmarkSplit.DEVELOPMENT for member in self.members):
            raise ValueError("nested prefixes may contain development records only")
        if not set(self.added_member_ids).issubset(set(self.member_ids)):
            raise ValueError("added_member_ids must be members of the prefix")
        expected_groups = tuple(sorted({member.structural_group_id for member in self.members}))
        if self.structural_group_ids != expected_groups:
            raise ValueError("structural_group_ids must match prefix members")
        if self.member_count != len(self.members):
            raise ValueError("member_count must match members")
        if self.added_member_count != len(self.added_member_ids):
            raise ValueError("added_member_count must match additions")
        _require_sha256(self.dataset_sha256, "dataset_sha256")
        if self.holdout_exposure_count != 0:
            raise ValueError("training prefixes require zero holdout exposure")
        expected_dataset_sha256 = _sha256({"members": [member.to_dict() for member in self.members]})
        if self.dataset_sha256 != expected_dataset_sha256:
            raise ValueError("dataset_sha256 does not match prefix members")
        expected_id = _sha256(_prefix_identity_payload(self))
        if self.prefix_id != f"training_prefix_{expected_id[:16]}":
            raise ValueError("prefix_id does not match prefix inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class PrefixCheckpointResult(JsonContract):
    """One repeated-seed checkpoint result on the fixed validation set."""

    schema_version: int
    checkpoint_id: str
    prefix_id: str
    seed: int
    observations: tuple[BehaviorRunObservation, ...]
    checkpoint_sha256: str

    @classmethod
    def create(
        cls,
        *,
        prefix_id: str,
        seed: int,
        observations: tuple[BehaviorRunObservation, ...],
    ) -> PrefixCheckpointResult:
        payload = {
            "prefix_id": prefix_id,
            "seed": seed,
            "observations": [item.to_dict() for item in observations],
        }
        checkpoint_sha256 = _sha256(payload)
        return cls(
            schema_version=PREFIX_SCHEMA_VERSION,
            checkpoint_id=f"prefix_checkpoint_{checkpoint_sha256[:16]}",
            prefix_id=prefix_id,
            seed=seed,
            observations=observations,
            checkpoint_sha256=checkpoint_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != PREFIX_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PREFIX_SCHEMA_VERSION}")
        if CHECKPOINT_ID_PATTERN.fullmatch(self.checkpoint_id) is None:
            raise ValueError("checkpoint_id must be a stable prefix checkpoint ID")
        if PREFIX_ID_PATTERN.fullmatch(self.prefix_id) is None:
            raise ValueError("prefix_id must be a stable training prefix ID")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not self.observations:
            raise ValueError("observations cannot be empty")
        if any(observation.split is not BenchmarkSplit.VALIDATION for observation in self.observations):
            raise ValueError("checkpoint observations must be validation-only")
        scenario_ids = tuple(item.scenario_id for item in self.observations)
        if len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("checkpoint observations cannot contain duplicate scenarios")
        if any(item.run_id != f"{self.prefix_id}:seed_{self.seed}" for item in self.observations):
            raise ValueError("observation run IDs must bind to prefix and seed")
        _require_sha256(self.checkpoint_sha256, "checkpoint_sha256")
        expected_sha256 = _sha256(
            {
                "prefix_id": self.prefix_id,
                "seed": self.seed,
                "observations": [item.to_dict() for item in self.observations],
            }
        )
        if self.checkpoint_sha256 != expected_sha256:
            raise ValueError("checkpoint_sha256 does not match checkpoint inputs")
        if self.checkpoint_id != f"prefix_checkpoint_{expected_sha256[:16]}":
            raise ValueError("checkpoint_id does not match checkpoint inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class PairedPrefixComparison(JsonContract):
    """Paired delta, structural-group uncertainty, and hard gates for two prefixes."""

    schema_version: int
    comparison_id: str
    baseline_prefix_id: str
    candidate_prefix_id: str
    paired_scenario_count: int
    paired_structural_group_count: int
    mean_delta: float
    lower_confidence: float
    upper_confidence: float
    mean_hard_failure_delta: float
    maximum_hard_failure_regression: float
    hard_non_regression_passed: bool
    materially_improved: bool
    comparison_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != PREFIX_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PREFIX_SCHEMA_VERSION}")
        if COMPARISON_ID_PATTERN.fullmatch(self.comparison_id) is None:
            raise ValueError("comparison_id must be a stable prefix comparison ID")
        if self.paired_scenario_count < 1 or self.paired_structural_group_count < 1:
            raise ValueError("paired counts must be positive")
        if self.lower_confidence > self.mean_delta or self.mean_delta > self.upper_confidence:
            raise ValueError("confidence interval must contain mean delta")
        for field, value in (
            ("mean_delta", self.mean_delta),
            ("lower_confidence", self.lower_confidence),
            ("upper_confidence", self.upper_confidence),
            ("mean_hard_failure_delta", self.mean_hard_failure_delta),
            ("maximum_hard_failure_regression", self.maximum_hard_failure_regression),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{field} must be finite")
        _require_sha256(self.comparison_sha256, "comparison_sha256")
        expected_sha256 = _sha256(_comparison_payload(self))
        if self.comparison_sha256 != expected_sha256:
            raise ValueError("comparison_sha256 does not match comparison evidence")
        if self.comparison_id != f"prefix_comparison_{expected_sha256[:16]}":
            raise ValueError("comparison_id does not match comparison evidence")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class DatasetPrefixLearningCurveReport(JsonContract):
    """Paired prefix learning curve, uncertainty, hard gates, and selection."""

    schema_version: int
    report_id: str
    dataset_version: str
    policy: DatasetPrefixSelectionPolicy
    prefixes: tuple[NestedTrainingPrefix, ...]
    checkpoints: tuple[PrefixCheckpointResult, ...]
    validation_scenario_ids: tuple[str, ...]
    validation_seed_ids: tuple[int, ...]
    comparisons: tuple[PairedPrefixComparison, ...]
    selected_prefix_id: str
    stop_reason: StopSelectionReason
    holdout_exposure_count: int
    report_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != PREFIX_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PREFIX_SCHEMA_VERSION}")
        if LEARNING_REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable learning-curve ID")
        if not self.prefixes or not self.validation_scenario_ids:
            raise ValueError("prefixes and validation scenarios cannot be empty")
        if self.holdout_exposure_count != 0:
            raise ValueError("learning-curve selection requires zero holdout exposure")
        prefix_ids = tuple(prefix.prefix_id for prefix in self.prefixes)
        if self.selected_prefix_id not in prefix_ids:
            raise ValueError("selected_prefix_id must reference the prefix chain")
        if len(self.comparisons) != len(self.prefixes) - 1:
            raise ValueError("comparisons must cover every adjacent prefix pair")
        if not isinstance(self.stop_reason, StopSelectionReason):
            raise TypeError("stop_reason must be a StopSelectionReason")
        _require_sha256(self.report_sha256, "report_sha256")
        expected_sha256 = _sha256(_learning_report_payload(self))
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match learning-curve evidence")
        if self.report_id != f"learning_curve_{expected_sha256[:16]}":
            raise ValueError("report_id does not match learning-curve evidence")
        self.to_dict()


def build_nested_training_prefixes(
    *,
    dataset_version: str,
    additions: tuple[tuple[str, tuple[TrainingPrefixMember, ...]], ...],
    seed: int,
) -> tuple[NestedTrainingPrefix, ...]:
    """Build immutable development-only nested prefixes with exact additions."""
    _require_nonempty(dataset_version, "dataset_version")
    if not additions:
        raise ValueError("additions cannot be empty")
    prefixes: list[NestedTrainingPrefix] = []
    seen_example_ids: set[str] = set()
    parent: NestedTrainingPrefix | None = None
    for prefix_version, members in additions:
        _require_nonempty(prefix_version, "prefix_version")
        if any(member.example_id in seen_example_ids for member in members):
            raise PrefixCurveError("nested additions contain a duplicate example ID")
        prefix = NestedTrainingPrefix.create(
            dataset_version=dataset_version,
            prefix_version=prefix_version,
            added_members=members,
            parent=parent,
            seed=seed,
        )
        prefixes.append(prefix)
        seen_example_ids.update(prefix.added_member_ids)
        parent = prefix
    return tuple(prefixes)


def build_learning_curve_report(
    prefixes: tuple[NestedTrainingPrefix, ...],
    checkpoints: tuple[PrefixCheckpointResult, ...],
    *,
    policy: DatasetPrefixSelectionPolicy,
    holdout_exposure_count: int = 0,
) -> DatasetPrefixLearningCurveReport:
    """Compare fixed-validation checkpoints across immutable nested prefixes."""
    if not prefixes:
        raise PrefixCurveError("prefixes cannot be empty")
    if holdout_exposure_count != 0:
        raise PrefixCurveError("holdout exposure must remain zero")
    if any(prefix.dataset_version != prefixes[0].dataset_version for prefix in prefixes):
        raise PrefixCurveError("prefix chain must use one dataset version")
    _validate_prefix_chain(prefixes)
    checkpoint_map: dict[str, list[PrefixCheckpointResult]] = {}
    for checkpoint in checkpoints:
        checkpoint_map.setdefault(checkpoint.prefix_id, []).append(checkpoint)
    if set(checkpoint_map) != {prefix.prefix_id for prefix in prefixes}:
        raise PrefixCurveError("checkpoints must cover every prefix exactly")

    first_checkpoint = checkpoint_map[prefixes[0].prefix_id][0]
    validation_ids = tuple(item.scenario_id for item in first_checkpoint.observations)
    seed_ids = tuple(sorted(item.seed for item in checkpoint_map[prefixes[0].prefix_id]))
    if not seed_ids or len(set(seed_ids)) != len(seed_ids):
        raise PrefixCurveError("prefix checkpoints require unique repeated seeds")
    for prefix in prefixes:
        current = checkpoint_map[prefix.prefix_id]
        if tuple(sorted(item.seed for item in current)) != seed_ids:
            raise PrefixCurveError("validation seed set changed across prefixes")
        for checkpoint in current:
            ids = tuple(item.scenario_id for item in checkpoint.observations)
            if ids != validation_ids:
                raise PrefixCurveError("validation scenarios changed across prefixes")

    prefix_statistics = {
        prefix.prefix_id: _aggregate_checkpoint_statistics(
            checkpoint_map[prefix.prefix_id], validation_ids
        )
        for prefix in prefixes
    }
    comparisons = tuple(
        _build_comparison(
            baseline=prefixes[index - 1],
            candidate=prefixes[index],
            baseline_stats=prefix_statistics[prefixes[index - 1].prefix_id],
            candidate_stats=prefix_statistics[prefixes[index].prefix_id],
            validation_ids=validation_ids,
            policy=policy,
        )
        for index in range(1, len(prefixes))
    )
    selected_index = 0
    stop_reason = StopSelectionReason.ALL_PREFIXES_EVALUATED
    for index, comparison in enumerate(comparisons, start=1):
        if not comparison.hard_non_regression_passed:
            stop_reason = StopSelectionReason.HARD_NON_REGRESSION
            break
        if not comparison.materially_improved:
            stop_reason = StopSelectionReason.NO_MATERIAL_IMPROVEMENT
            break
        selected_index = index
    report_seed = {
        "dataset_version": prefixes[0].dataset_version,
        "policy": policy.to_dict(),
        "prefixes": [item.to_dict() for item in prefixes],
        "checkpoints": [
            item.to_dict()
            for prefix in prefixes
            for item in sorted(checkpoint_map[prefix.prefix_id], key=lambda value: value.seed)
        ],
        "validation_scenario_ids": list(validation_ids),
        "validation_seed_ids": list(seed_ids),
        "comparisons": [item.to_dict() for item in comparisons],
        "selected_prefix_id": prefixes[selected_index].prefix_id,
        "stop_reason": stop_reason.value,
        "holdout_exposure_count": 0,
    }
    report_sha256 = _sha256(report_seed)
    ordered_checkpoints = tuple(
        item
        for prefix in prefixes
        for item in sorted(checkpoint_map[prefix.prefix_id], key=lambda value: value.seed)
    )
    return DatasetPrefixLearningCurveReport(
        schema_version=PREFIX_SCHEMA_VERSION,
        report_id=f"learning_curve_{report_sha256[:16]}",
        dataset_version=prefixes[0].dataset_version,
        policy=policy,
        prefixes=prefixes,
        checkpoints=ordered_checkpoints,
        validation_scenario_ids=validation_ids,
        validation_seed_ids=seed_ids,
        comparisons=comparisons,
        selected_prefix_id=prefixes[selected_index].prefix_id,
        stop_reason=stop_reason,
        holdout_exposure_count=0,
        report_sha256=report_sha256,
    )


def _aggregate_checkpoint_statistics(
    checkpoints: list[PrefixCheckpointResult],
    validation_ids: tuple[str, ...],
) -> dict[str, dict[str, object]]:
    grouped = {
        scenario_id: {
            "correctness": [],
            "hard_failure": [],
            "structural_group_id": "",
        }
        for scenario_id in validation_ids
    }
    for checkpoint in checkpoints:
        for observation in checkpoint.observations:
            item = grouped[observation.scenario_id]
            item["correctness"].append(observation.correctness)
            item["hard_failure"].append(observation.hard_failure_fraction)
            item["structural_group_id"] = observation.structural_group_id
    result: dict[str, dict[str, object]] = {}
    for scenario_id, item in grouped.items():
        correctness = item["correctness"]
        hard_failure = item["hard_failure"]
        if not isinstance(correctness, list) or not isinstance(hard_failure, list):
            raise AssertionError("checkpoint statistics must remain list values")
        result[scenario_id] = {
            "correctness": sum(correctness) / len(correctness),
            "hard_failure": sum(hard_failure) / len(hard_failure),
            "structural_group_id": item["structural_group_id"],
        }
    return result


def _build_comparison(
    *,
    baseline: NestedTrainingPrefix,
    candidate: NestedTrainingPrefix,
    baseline_stats: dict[str, dict[str, object]],
    candidate_stats: dict[str, dict[str, object]],
    validation_ids: tuple[str, ...],
    policy: DatasetPrefixSelectionPolicy,
) -> PairedPrefixComparison:
    grouped_deltas: dict[str, list[float]] = {}
    hard_deltas: list[float] = []
    for scenario_id in validation_ids:
        before = baseline_stats[scenario_id]
        after = candidate_stats[scenario_id]
        if before["structural_group_id"] != after["structural_group_id"]:
            raise PrefixCurveError("structural group changed across paired validation")
        group_id = str(before["structural_group_id"])
        grouped_deltas.setdefault(group_id, []).append(
            float(after["correctness"]) - float(before["correctness"])
        )
        hard_deltas.append(
            float(after["hard_failure"]) - float(before["hard_failure"])
        )
    group_means = tuple(
        sum(values) / len(values) for _, values in sorted(grouped_deltas.items())
    )
    mean_delta = sum(
        delta
        for values in grouped_deltas.values()
        for delta in values
    ) / len(validation_ids)
    lower, upper = _bootstrap_group_interval(
        group_means,
        samples=policy.bootstrap_samples,
        seed=policy.bootstrap_seed,
        confidence_level=policy.confidence_level,
    )
    maximum_hard_regression = max(hard_deltas, default=0.0)
    hard_passed = maximum_hard_regression <= policy.maximum_hard_failure_regression
    materially_improved = (
        mean_delta >= policy.minimum_material_improvement and lower > 0.0
    )
    payload = {
        "baseline_prefix_id": baseline.prefix_id,
        "candidate_prefix_id": candidate.prefix_id,
        "paired_scenario_count": len(validation_ids),
        "paired_structural_group_count": len(group_means),
        "mean_delta": mean_delta,
        "lower_confidence": lower,
        "upper_confidence": upper,
        "mean_hard_failure_delta": sum(hard_deltas) / len(hard_deltas),
        "maximum_hard_failure_regression": maximum_hard_regression,
        "hard_non_regression_passed": hard_passed,
        "materially_improved": materially_improved,
    }
    comparison_sha256 = _sha256(payload)
    return PairedPrefixComparison(
        schema_version=PREFIX_SCHEMA_VERSION,
        comparison_id=f"prefix_comparison_{comparison_sha256[:16]}",
        baseline_prefix_id=baseline.prefix_id,
        candidate_prefix_id=candidate.prefix_id,
        paired_scenario_count=len(validation_ids),
        paired_structural_group_count=len(group_means),
        mean_delta=mean_delta,
        lower_confidence=lower,
        upper_confidence=upper,
        mean_hard_failure_delta=sum(hard_deltas) / len(hard_deltas),
        maximum_hard_failure_regression=maximum_hard_regression,
        hard_non_regression_passed=hard_passed,
        materially_improved=materially_improved,
        comparison_sha256=comparison_sha256,
    )


def _bootstrap_group_interval(
    group_deltas: tuple[float, ...],
    *,
    samples: int,
    seed: int,
    confidence_level: float,
) -> tuple[float, float]:
    if not group_deltas:
        raise PrefixCurveError("group bootstrap requires structural-group deltas")
    rng = random.Random(seed)
    estimates = tuple(
        sum(rng.choices(group_deltas, k=len(group_deltas))) / len(group_deltas)
        for _ in range(samples)
    )
    ordered = tuple(sorted(estimates))
    tail = (1.0 - confidence_level) / 2.0
    lower_index = min(len(ordered) - 1, max(0, int(tail * len(ordered))))
    upper_index = min(
        len(ordered) - 1,
        max(0, int((1.0 - tail) * len(ordered))),
    )
    return ordered[lower_index], ordered[upper_index]


def _validate_prefix_chain(prefixes: tuple[NestedTrainingPrefix, ...]) -> None:
    previous: NestedTrainingPrefix | None = None
    previous_ids: set[str] = set()
    for prefix in prefixes:
        if previous is None:
            if prefix.parent_prefix_id is not None:
                raise PrefixCurveError("prefix chain must begin at a root")
        else:
            if prefix.parent_prefix_id != previous.prefix_id:
                raise PrefixCurveError("prefix chain does not match parent IDs")
            if prefix.parent_dataset_sha256 != previous.dataset_sha256:
                raise PrefixCurveError("prefix parent hash does not match prior dataset")
            if not previous_ids.issubset(prefix.member_ids):
                raise PrefixCurveError("adjacent prefixes are not true supersets")
        previous_ids = set(prefix.member_ids)
        previous = prefix


def _prefix_identity_payload(prefix: NestedTrainingPrefix) -> dict[str, JSONValue]:
    return {
        "dataset_version": prefix.dataset_version,
        "prefix_version": prefix.prefix_version,
        "parent_prefix_id": prefix.parent_prefix_id,
        "parent_dataset_sha256": prefix.parent_dataset_sha256,
        "seed": prefix.seed,
        "member_ids": list(prefix.member_ids),
        "added_member_ids": list(prefix.added_member_ids),
        "structural_group_ids": list(prefix.structural_group_ids),
        "dataset_sha256": prefix.dataset_sha256,
        "holdout_exposure_count": prefix.holdout_exposure_count,
    }


def _comparison_payload(comparison: PairedPrefixComparison) -> dict[str, JSONValue]:
    return {
        "baseline_prefix_id": comparison.baseline_prefix_id,
        "candidate_prefix_id": comparison.candidate_prefix_id,
        "paired_scenario_count": comparison.paired_scenario_count,
        "paired_structural_group_count": comparison.paired_structural_group_count,
        "mean_delta": comparison.mean_delta,
        "lower_confidence": comparison.lower_confidence,
        "upper_confidence": comparison.upper_confidence,
        "mean_hard_failure_delta": comparison.mean_hard_failure_delta,
        "maximum_hard_failure_regression": comparison.maximum_hard_failure_regression,
        "hard_non_regression_passed": comparison.hard_non_regression_passed,
        "materially_improved": comparison.materially_improved,
    }


def _learning_report_payload(
    report: DatasetPrefixLearningCurveReport,
) -> dict[str, JSONValue]:
    return {
        "dataset_version": report.dataset_version,
        "policy": report.policy.to_dict(),
        "prefixes": [item.to_dict() for item in report.prefixes],
        "checkpoints": [item.to_dict() for item in report.checkpoints],
        "validation_scenario_ids": list(report.validation_scenario_ids),
        "validation_seed_ids": list(report.validation_seed_ids),
        "comparisons": [item.to_dict() for item in report.comparisons],
        "selected_prefix_id": report.selected_prefix_id,
        "stop_reason": report.stop_reason.value,
        "holdout_exposure_count": report.holdout_exposure_count,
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
