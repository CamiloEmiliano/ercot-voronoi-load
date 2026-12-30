"""Deterministic, split-safe synthetic scenario expansion for ADR-00014."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re

from bayes_demand_fcst.eda.benchmark import (
    ArtifactMode,
    BenchmarkPromptSpec,
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkToolRegistrySnapshot,
    DifficultyBand,
    EvidenceState,
    ScientificRisk,
    SessionState,
    build_tool_registry_snapshot,
)
from bayes_demand_fcst.eda.benchmark.loader import BenchmarkRegistryLoad
from bayes_demand_fcst.eda.contracts import JsonContract

from .compiler import (
    COMPILED_STATE_ID_PATTERN,
    CompiledDecisionState,
    DEFAULT_COMPILER_VERSION,
    ScenarioMutation,
    compile_benchmark_scenario,
)

EXPANSION_SCHEMA_VERSION = 1
REGION_ID_PATTERN = re.compile(r"behavior_region_[0-9a-f]{16}")
POLICY_ID_PATTERN = re.compile(r"expansion_policy_[0-9a-f]{16}")
VARIANT_ID_PATTERN = re.compile(r"expanded_variant_[0-9a-f]{16}")
COVERAGE_ID_PATTERN = re.compile(r"expansion_coverage_[0-9a-f]{16}")
REPORT_ID_PATTERN = re.compile(r"expansion_report_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class ExpansionRole(StrEnum):
    POSITIVE = "positive"
    NEAR_MISS = "near_miss"
    REGRESSION_ANCHOR = "regression_anchor"


class ExpansionCoverageStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNCOVERED = "uncovered"


@dataclass(frozen=True, slots=True)
class SyntheticExpansionPolicy(JsonContract):
    """Frozen bounds and required triad roles for one expansion run."""

    schema_version: int
    policy_id: str
    policy_version: str
    max_total_variants: int
    max_triads_per_region: int
    allowed_splits: tuple[BenchmarkSplit, ...]
    required_roles: tuple[ExpansionRole, ...]

    @classmethod
    def create(
        cls,
        *,
        policy_version: str,
        max_total_variants: int,
        max_triads_per_region: int,
        allowed_splits: tuple[BenchmarkSplit, ...] = (BenchmarkSplit.DEVELOPMENT,),
    ) -> SyntheticExpansionPolicy:
        roles = tuple(role for role in ExpansionRole)
        canonical = {
            "policy_version": policy_version,
            "max_total_variants": max_total_variants,
            "max_triads_per_region": max_triads_per_region,
            "allowed_splits": [split.value for split in allowed_splits],
            "required_roles": [role.value for role in roles],
        }
        return cls(
            schema_version=EXPANSION_SCHEMA_VERSION,
            policy_id=f"expansion_policy_{_sha256(canonical)[:16]}",
            policy_version=policy_version,
            max_total_variants=max_total_variants,
            max_triads_per_region=max_triads_per_region,
            allowed_splits=allowed_splits,
            required_roles=roles,
        )

    def __post_init__(self) -> None:
        if self.schema_version != EXPANSION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {EXPANSION_SCHEMA_VERSION}")
        if POLICY_ID_PATTERN.fullmatch(self.policy_id) is None:
            raise ValueError("policy_id must be a stable expansion policy ID")
        _require_nonempty(self.policy_version, "policy_version")
        if type(self.max_total_variants) is not int or self.max_total_variants < 1:
            raise ValueError("max_total_variants must be a positive integer")
        if type(self.max_triads_per_region) is not int or self.max_triads_per_region < 1:
            raise ValueError("max_triads_per_region must be a positive integer")
        if not self.allowed_splits or any(
            not isinstance(split, BenchmarkSplit) for split in self.allowed_splits
        ):
            raise ValueError("allowed_splits must contain BenchmarkSplit values")
        if len(set(self.allowed_splits)) != len(self.allowed_splits):
            raise ValueError("allowed_splits cannot contain duplicates")
        if self.allowed_splits != (BenchmarkSplit.DEVELOPMENT,):
            raise ValueError("allowed_splits must contain development only")
        if self.required_roles != tuple(role for role in ExpansionRole):
            raise ValueError("required_roles must contain the complete expansion triad")
        expected_id = _sha256(
            {
                "policy_version": self.policy_version,
                "max_total_variants": self.max_total_variants,
                "max_triads_per_region": self.max_triads_per_region,
                "allowed_splits": [split.value for split in self.allowed_splits],
                "required_roles": [role.value for role in self.required_roles],
            }
        )
        if self.policy_id != f"expansion_policy_{expected_id[:16]}":
            raise ValueError("policy_id does not match expansion policy inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SyntheticRegionRequest(JsonContract):
    """One requested structural region and its bounded triad count."""

    schema_version: int
    region_id: str
    source_scenario_id: str
    artifact_mode: ArtifactMode
    evidence_state: EvidenceState
    session_state: SessionState
    scientific_risk: ScientificRisk
    difficulty_band: DifficultyBand
    triad_count: int

    @classmethod
    def create(
        cls,
        *,
        source_scenario_id: str,
        artifact_mode: ArtifactMode,
        evidence_state: EvidenceState,
        session_state: SessionState,
        scientific_risk: ScientificRisk,
        difficulty_band: DifficultyBand,
        triad_count: int = 1,
    ) -> SyntheticRegionRequest:
        canonical = {
            "source_scenario_id": source_scenario_id,
            "artifact_mode": artifact_mode.value,
            "evidence_state": evidence_state.value,
            "session_state": session_state.value,
            "scientific_risk": scientific_risk.value,
            "difficulty_band": difficulty_band.value,
            "triad_count": triad_count,
        }
        return cls(
            schema_version=EXPANSION_SCHEMA_VERSION,
            region_id=f"behavior_region_{_sha256(canonical)[:16]}",
            source_scenario_id=source_scenario_id,
            artifact_mode=artifact_mode,
            evidence_state=evidence_state,
            session_state=session_state,
            scientific_risk=scientific_risk,
            difficulty_band=difficulty_band,
            triad_count=triad_count,
        )

    def __post_init__(self) -> None:
        if self.schema_version != EXPANSION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {EXPANSION_SCHEMA_VERSION}")
        if REGION_ID_PATTERN.fullmatch(self.region_id) is None:
            raise ValueError("region_id must be a stable behavior-region ID")
        if not self.source_scenario_id.startswith("scenario_"):
            raise ValueError("source_scenario_id must be a stable scenario identifier")
        for field, value, enum_type in (
            ("artifact_mode", self.artifact_mode, ArtifactMode),
            ("evidence_state", self.evidence_state, EvidenceState),
            ("session_state", self.session_state, SessionState),
            ("scientific_risk", self.scientific_risk, ScientificRisk),
            ("difficulty_band", self.difficulty_band, DifficultyBand),
        ):
            if not isinstance(value, enum_type):
                raise TypeError(f"{field} has the wrong taxonomy type")
        if type(self.triad_count) is not int or self.triad_count < 1:
            raise ValueError("triad_count must be a positive integer")
        expected_id = _sha256(
            {
                "source_scenario_id": self.source_scenario_id,
                "artifact_mode": self.artifact_mode.value,
                "evidence_state": self.evidence_state.value,
                "session_state": self.session_state.value,
                "scientific_risk": self.scientific_risk.value,
                "difficulty_band": self.difficulty_band.value,
                "triad_count": self.triad_count,
            }
        )
        if self.region_id != f"behavior_region_{expected_id[:16]}":
            raise ValueError("region_id does not match region inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ExpandedScenarioVariant(JsonContract):
    """One typed role within a structurally bounded expansion triad."""

    schema_version: int
    variant_id: str
    region_id: str
    source_scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    triad_index: int
    role: ExpansionRole
    compiled_state: CompiledDecisionState

    @classmethod
    def create(
        cls,
        *,
        region: SyntheticRegionRequest,
        state: CompiledDecisionState,
        triad_index: int,
        role: ExpansionRole,
    ) -> ExpandedScenarioVariant:
        canonical = {
            "region_id": region.region_id,
            "source_scenario_id": state.source_scenario_id,
            "structural_group_id": state.structural_group_id,
            "split": state.split.value,
            "triad_index": triad_index,
            "role": role.value,
            "compiled_id": state.compiled_id,
            "state_sha256": state.state_sha256,
        }
        return cls(
            schema_version=EXPANSION_SCHEMA_VERSION,
            variant_id=f"expanded_variant_{_sha256(canonical)[:16]}",
            region_id=region.region_id,
            source_scenario_id=state.source_scenario_id,
            structural_group_id=state.structural_group_id,
            split=state.split,
            triad_index=triad_index,
            role=role,
            compiled_state=state,
        )

    def __post_init__(self) -> None:
        if self.schema_version != EXPANSION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {EXPANSION_SCHEMA_VERSION}")
        if VARIANT_ID_PATTERN.fullmatch(self.variant_id) is None:
            raise ValueError("variant_id must be a stable expanded-variant ID")
        if REGION_ID_PATTERN.fullmatch(self.region_id) is None:
            raise ValueError("region_id must be a stable behavior-region ID")
        if self.triad_index < 0:
            raise ValueError("triad_index cannot be negative")
        if not isinstance(self.role, ExpansionRole):
            raise TypeError("role must be an ExpansionRole")
        if not isinstance(self.compiled_state, CompiledDecisionState):
            raise TypeError("compiled_state must be a CompiledDecisionState")
        if self.source_scenario_id != self.compiled_state.source_scenario_id:
            raise ValueError("variant source scenario must match compiled state")
        if self.structural_group_id != self.compiled_state.structural_group_id:
            raise ValueError("variant structural group must match compiled state")
        if self.split is not self.compiled_state.split:
            raise ValueError("variant split must match compiled state")
        expected_id = _sha256(
            {
                "region_id": self.region_id,
                "source_scenario_id": self.source_scenario_id,
                "structural_group_id": self.structural_group_id,
                "split": self.split.value,
                "triad_index": self.triad_index,
                "role": self.role.value,
                "compiled_id": self.compiled_state.compiled_id,
                "state_sha256": self.compiled_state.state_sha256,
            }
        )
        if self.variant_id != f"expanded_variant_{expected_id[:16]}":
            raise ValueError("variant_id does not match expansion inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class RegionExpansionCoverage(JsonContract):
    """Accepted, rejected, or uncovered result for one requested region."""

    schema_version: int
    coverage_id: str
    region_id: str
    source_scenario_id: str
    status: ExpansionCoverageStatus
    requested_triad_count: int
    accepted_triad_count: int
    generated_variant_ids: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        if self.schema_version != EXPANSION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {EXPANSION_SCHEMA_VERSION}")
        if COVERAGE_ID_PATTERN.fullmatch(self.coverage_id) is None:
            raise ValueError("coverage_id must be a stable expansion coverage ID")
        if REGION_ID_PATTERN.fullmatch(self.region_id) is None:
            raise ValueError("region_id must be a stable behavior-region ID")
        if not isinstance(self.status, ExpansionCoverageStatus):
            raise TypeError("status must be an ExpansionCoverageStatus")
        if self.requested_triad_count < 1 or self.accepted_triad_count < 0:
            raise ValueError("triad counts must be non-negative with positive request count")
        if len(self.generated_variant_ids) != self.accepted_triad_count * 3:
            raise ValueError("accepted triads must produce exactly three variants")
        if any(VARIANT_ID_PATTERN.fullmatch(value) is None for value in self.generated_variant_ids):
            raise ValueError("generated_variant_ids must contain stable variant IDs")
        if len(set(self.generated_variant_ids)) != len(self.generated_variant_ids):
            raise ValueError("generated_variant_ids cannot contain duplicates")
        _require_nonempty(self.reason, "reason")
        if self.status is ExpansionCoverageStatus.ACCEPTED and self.accepted_triad_count == 0:
            raise ValueError("accepted coverage requires at least one triad")
        if self.status is not ExpansionCoverageStatus.ACCEPTED and self.accepted_triad_count:
            raise ValueError("rejected or uncovered coverage cannot contain accepted triads")
        expected_id = _coverage_id(
            region_id=self.region_id,
            source_scenario_id=self.source_scenario_id,
            status=self.status,
            requested_triad_count=self.requested_triad_count,
            accepted_triad_count=self.accepted_triad_count,
            generated_variant_ids=self.generated_variant_ids,
            reason=self.reason,
        )
        if self.coverage_id != expected_id:
            raise ValueError("coverage_id does not match coverage inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class SyntheticExpansionReport(JsonContract):
    """Deterministic accepted/rejected/uncovered coverage for one expansion run."""

    schema_version: int
    report_id: str
    dataset_version: str
    compiler_version: str
    policy: SyntheticExpansionPolicy
    variants: tuple[ExpandedScenarioVariant, ...]
    coverage: tuple[RegionExpansionCoverage, ...]
    accepted_variant_count: int
    accepted_triad_count: int
    rejected_region_count: int
    uncovered_region_count: int
    report_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != EXPANSION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {EXPANSION_SCHEMA_VERSION}")
        if REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable expansion report ID")
        if SHA256_PATTERN.fullmatch(self.report_sha256) is None:
            raise ValueError("report_sha256 must be a lowercase SHA-256 digest")
        if not isinstance(self.policy, SyntheticExpansionPolicy):
            raise TypeError("policy must be a SyntheticExpansionPolicy")
        if any(not isinstance(item, ExpandedScenarioVariant) for item in self.variants):
            raise TypeError("variants must contain ExpandedScenarioVariant values")
        if any(not isinstance(item, RegionExpansionCoverage) for item in self.coverage):
            raise TypeError("coverage must contain RegionExpansionCoverage values")
        expected_accepted_triads = sum(
            item.accepted_triad_count for item in self.coverage
        )
        expected_rejected = sum(
            item.status is ExpansionCoverageStatus.REJECTED for item in self.coverage
        )
        expected_uncovered = sum(
            item.status is ExpansionCoverageStatus.UNCOVERED for item in self.coverage
        )
        if self.accepted_triad_count != expected_accepted_triads:
            raise ValueError("accepted_triad_count must match coverage")
        if self.accepted_variant_count != len(self.variants):
            raise ValueError("accepted_variant_count must match variants")
        if self.accepted_variant_count != self.accepted_triad_count * len(
            self.policy.required_roles
        ):
            raise ValueError("variant count must match complete triads")
        if self.rejected_region_count != expected_rejected:
            raise ValueError("rejected_region_count must match coverage")
        if self.uncovered_region_count != expected_uncovered:
            raise ValueError("uncovered_region_count must match coverage")
        canonical = _report_payload(
            dataset_version=self.dataset_version,
            compiler_version=self.compiler_version,
            policy=self.policy,
            variants=self.variants,
            coverage=self.coverage,
            accepted_variant_count=self.accepted_variant_count,
            accepted_triad_count=self.accepted_triad_count,
            rejected_region_count=self.rejected_region_count,
            uncovered_region_count=self.uncovered_region_count,
        )
        if self.report_sha256 != _sha256(canonical):
            raise ValueError("report_sha256 does not match expansion evidence")
        if self.report_id != f"expansion_report_{self.report_sha256[:16]}":
            raise ValueError("report_id does not match expansion evidence")
        self.to_dict()

    @classmethod
    def create(
        cls,
        *,
        dataset_version: str,
        compiler_version: str,
        policy: SyntheticExpansionPolicy,
        variants: tuple[ExpandedScenarioVariant, ...],
        coverage: tuple[RegionExpansionCoverage, ...],
    ) -> SyntheticExpansionReport:
        accepted_variant_count = len(variants)
        accepted_triad_count = sum(item.accepted_triad_count for item in coverage)
        rejected_region_count = sum(
            item.status is ExpansionCoverageStatus.REJECTED for item in coverage
        )
        uncovered_region_count = sum(
            item.status is ExpansionCoverageStatus.UNCOVERED for item in coverage
        )
        canonical = _report_payload(
            dataset_version=dataset_version,
            compiler_version=compiler_version,
            policy=policy,
            variants=variants,
            coverage=coverage,
            accepted_variant_count=accepted_variant_count,
            accepted_triad_count=accepted_triad_count,
            rejected_region_count=rejected_region_count,
            uncovered_region_count=uncovered_region_count,
        )
        report_sha256 = _sha256(canonical)
        return cls(
            schema_version=EXPANSION_SCHEMA_VERSION,
            report_id=f"expansion_report_{report_sha256[:16]}",
            dataset_version=dataset_version,
            compiler_version=compiler_version,
            policy=policy,
            variants=variants,
            coverage=coverage,
            accepted_variant_count=accepted_variant_count,
            accepted_triad_count=accepted_triad_count,
            rejected_region_count=rejected_region_count,
            uncovered_region_count=uncovered_region_count,
            report_sha256=report_sha256,
        )


def expand_synthetic_scenarios(
    registry_load: BenchmarkRegistryLoad,
    prompt_spec: BenchmarkPromptSpec,
    *,
    requests: tuple[SyntheticRegionRequest, ...],
    policy: SyntheticExpansionPolicy,
    dataset_version: str,
    compiler_version: str = DEFAULT_COMPILER_VERSION,
    tool_registry: BenchmarkToolRegistrySnapshot | None = None,
) -> SyntheticExpansionReport:
    """Expand development-only scenarios into complete bounded structural triads."""
    if not isinstance(registry_load, BenchmarkRegistryLoad):
        raise TypeError("registry_load must be a BenchmarkRegistryLoad")
    if not isinstance(prompt_spec, BenchmarkPromptSpec):
        raise TypeError("prompt_spec must be a BenchmarkPromptSpec")
    if not isinstance(policy, SyntheticExpansionPolicy):
        raise TypeError("policy must be a SyntheticExpansionPolicy")
    _require_nonempty(dataset_version, "dataset_version")
    _require_nonempty(compiler_version, "compiler_version")
    if not requests:
        raise ValueError("requests cannot be empty")
    if any(not isinstance(request, SyntheticRegionRequest) for request in requests):
        raise TypeError("requests must contain SyntheticRegionRequest values")
    region_ids = tuple(request.region_id for request in requests)
    if len(set(region_ids)) != len(region_ids):
        raise ValueError("requests cannot contain duplicate region IDs")

    registry_snapshot = tool_registry or build_tool_registry_snapshot()
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in registry_load.registry.scenarios
    }
    variants: list[ExpandedScenarioVariant] = []
    coverage: list[RegionExpansionCoverage] = []
    for request in sorted(requests, key=lambda item: item.region_id):
        source = scenario_by_id.get(request.source_scenario_id)
        if source is None:
            coverage.append(
                _coverage(
                    request,
                    ExpansionCoverageStatus.UNCOVERED,
                    0,
                    (),
                    "source scenario is not present in the frozen registry",
                )
            )
            continue
        projected_variant_count = request.triad_count * len(policy.required_roles)
        if source.split not in policy.allowed_splits:
            coverage.append(
                _coverage(
                    request,
                    ExpansionCoverageStatus.REJECTED,
                    0,
                    (),
                    f"source split {source.split.value} is not an allowed development split",
                )
            )
            continue
        if request.triad_count > policy.max_triads_per_region:
            coverage.append(
                _coverage(
                    request,
                    ExpansionCoverageStatus.REJECTED,
                    0,
                    (),
                    "triads_per_region exceeds max_triads_per_region",
                )
            )
            continue
        if len(variants) + projected_variant_count > policy.max_total_variants:
            coverage.append(
                _coverage(
                    request,
                    ExpansionCoverageStatus.REJECTED,
                    0,
                    (),
                    "request exceeds max_total_variants",
                )
            )
            continue

        generated: list[ExpandedScenarioVariant] = []
        for triad_index in range(request.triad_count):
            for role in policy.required_roles:
                mutation = _role_mutation(request, source, role, triad_index, policy)
                state = compile_benchmark_scenario(
                    source,
                    prompt_spec,
                    benchmark_version=registry_load.registry.benchmark_version,
                    dataset_version=dataset_version,
                    compiler_version=compiler_version,
                    tool_registry=registry_snapshot,
                    mutation=mutation,
                )
                generated.append(
                    ExpandedScenarioVariant.create(
                        region=request,
                        state=state,
                        triad_index=triad_index,
                        role=role,
                    )
                )
        variants.extend(generated)
        coverage.append(
            _coverage(
                request,
                ExpansionCoverageStatus.ACCEPTED,
                request.triad_count,
                tuple(item.variant_id for item in generated),
                "generated complete positive, near-miss, and regression-anchor triads",
            )
        )

    role_order = {role: index for index, role in enumerate(ExpansionRole)}
    ordered_variants = tuple(
        sorted(
            variants,
            key=lambda item: (
                item.region_id,
                item.triad_index,
                role_order[item.role],
            ),
        )
    )
    ordered_coverage = tuple(sorted(coverage, key=lambda item: item.region_id))
    return SyntheticExpansionReport.create(
        dataset_version=dataset_version,
        compiler_version=compiler_version,
        policy=policy,
        variants=ordered_variants,
        coverage=ordered_coverage,
    )


def _role_mutation(
    request: SyntheticRegionRequest,
    source: BenchmarkScenario,
    role: ExpansionRole,
    triad_index: int,
    policy: SyntheticExpansionPolicy,
) -> ScenarioMutation:
    evidence_updates = {}
    source_evidence = source.input_evidence.get("evidence")
    if isinstance(source_evidence, dict):
        evidence_updates = {
            "adr14_expansion_role": role.value,
            "adr14_expansion_region": request.region_id,
            "adr14_expansion_triad_index": triad_index,
        }
    question_override = (
        f"Resolve the {role.value.replace('_', ' ')} structural variant for "
        f"{source.structural_group_id} using the permitted behavior only."
    )
    return ScenarioMutation.create(
        source_scenario_id=source.scenario_id,
        mutation_version=(
            f"{policy.policy_version}:{request.region_id}:{triad_index}:{role.value}"
        ),
        question_override=question_override,
        evidence_updates=evidence_updates,
        session_history_append=(
            {
                "round": len(source.session_history) + 1,
                "kind": "synthetic_expansion",
                "role": role.value,
                "region_id": request.region_id,
                "triad_index": triad_index,
            },
        ),
        artifact_mode=request.artifact_mode,
        evidence_state=request.evidence_state,
        session_state=request.session_state,
        scientific_risk=request.scientific_risk,
        difficulty_band=request.difficulty_band,
    )


def _coverage(
    request: SyntheticRegionRequest,
    status: ExpansionCoverageStatus,
    accepted_triad_count: int,
    generated_variant_ids: tuple[str, ...],
    reason: str,
) -> RegionExpansionCoverage:
    coverage_id = _coverage_id(
        region_id=request.region_id,
        source_scenario_id=request.source_scenario_id,
        status=status,
        requested_triad_count=request.triad_count,
        accepted_triad_count=accepted_triad_count,
        generated_variant_ids=generated_variant_ids,
        reason=reason,
    )
    return RegionExpansionCoverage(
        schema_version=EXPANSION_SCHEMA_VERSION,
        coverage_id=coverage_id,
        region_id=request.region_id,
        source_scenario_id=request.source_scenario_id,
        status=status,
        requested_triad_count=request.triad_count,
        accepted_triad_count=accepted_triad_count,
        generated_variant_ids=generated_variant_ids,
        reason=reason,
    )


def _coverage_id(
    *,
    region_id: str,
    source_scenario_id: str,
    status: ExpansionCoverageStatus,
    requested_triad_count: int,
    accepted_triad_count: int,
    generated_variant_ids: tuple[str, ...],
    reason: str,
) -> str:
    return f"expansion_coverage_{_sha256({
        'region_id': region_id,
        'source_scenario_id': source_scenario_id,
        'status': status.value,
        'requested_triad_count': requested_triad_count,
        'accepted_triad_count': accepted_triad_count,
        'generated_variant_ids': list(generated_variant_ids),
        'reason': reason,
    })[:16]}"


def _report_payload(
    *,
    dataset_version: str,
    compiler_version: str,
    policy: SyntheticExpansionPolicy,
    variants: tuple[ExpandedScenarioVariant, ...],
    coverage: tuple[RegionExpansionCoverage, ...],
    accepted_variant_count: int,
    accepted_triad_count: int,
    rejected_region_count: int,
    uncovered_region_count: int,
) -> dict[str, object]:
    return {
        "dataset_version": dataset_version,
        "compiler_version": compiler_version,
        "policy": policy.to_dict(),
        "variants": [item.to_dict() for item in variants],
        "coverage": [item.to_dict() for item in coverage],
        "accepted_variant_count": accepted_variant_count,
        "accepted_triad_count": accepted_triad_count,
        "rejected_region_count": rejected_region_count,
        "uncovered_region_count": uncovered_region_count,
    }


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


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
