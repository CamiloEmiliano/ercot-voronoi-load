"""Strict loading and split-integrity checks for benchmark registries."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import re
from typing import TypeVar, cast

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .contracts import (
    ArtifactMode,
    BehaviorFamily,
    BenchmarkRubric,
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkTerminalBehavior,
    DifficultyBand,
    EvidenceState,
    RequestedAction,
    ScientificRisk,
    SessionState,
)
from .registry import (
    BENCHMARK_REGISTRY_SCHEMA_VERSION,
    BenchmarkScenarioRegistry,
)

SPLIT_MANIFEST_SCHEMA_VERSION = 1
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_REQUIRED_SPLITS = frozenset(BenchmarkSplit)
_NEAR_DUPLICATE_POLICY = "reject_cross_split"
EnumType = TypeVar("EnumType", bound=StrEnum)

_REGISTRY_KEYS = {"schema_version", "registry_id", "benchmark_version", "scenarios"}
_SCENARIO_KEYS = {
    "schema_version",
    "scenario_id",
    "structural_group_id",
    "split",
    "behavior_family",
    "artifact_mode",
    "evidence_state",
    "session_state",
    "requested_action",
    "difficulty",
    "scientific_risks",
    "input_evidence",
    "active_finding_ids",
    "available_checks",
    "session_history",
    "budgets",
    "rubric",
    "known_data_contract_hazards",
}
_RUBRIC_KEYS = {
    "accepted_actions",
    "forbidden_actions",
    "required_finding_ids",
    "allowed_check_ids",
    "forbidden_check_ids",
    "expected_terminal_states",
    "requires_approval",
    "policy_notes",
}


class BenchmarkLoadError(ValueError):
    """A benchmark asset cannot be loaded without violating its contract."""


class BenchmarkSplitIntegrityError(BenchmarkLoadError):
    """A registry violates exact, structural, or split-leakage policy."""


@dataclass(frozen=True, slots=True)
class BenchmarkSplitManifest(JsonContract):
    """Deterministic coverage and integrity summary for one registry load."""

    schema_version: int
    manifest_id: str
    registry_id: str
    benchmark_version: str
    source_sha256: str
    scenario_counts: dict[str, int]
    scenario_ids: dict[str, tuple[str, ...]]
    structural_groups: dict[str, tuple[str, ...]]
    semantic_fingerprints: dict[str, str]
    near_duplicate_policy: str

    def __post_init__(self) -> None:
        if self.schema_version != SPLIT_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {SPLIT_MANIFEST_SCHEMA_VERSION}"
            )
        if SHA256_PATTERN.fullmatch(self.source_sha256) is None:
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if self.near_duplicate_policy != _NEAR_DUPLICATE_POLICY:
            raise ValueError("near_duplicate_policy is unsupported")
        if set(self.scenario_counts) != {split.value for split in BenchmarkSplit}:
            raise ValueError("scenario_counts must cover every benchmark split")
        if set(self.scenario_ids) != set(self.scenario_counts):
            raise ValueError("scenario_ids must cover every benchmark split")
        if set(self.structural_groups) != set(self.scenario_counts):
            raise ValueError("structural_groups must cover every benchmark split")
        expected_id = _make_split_manifest_id(
            registry_id=self.registry_id,
            benchmark_version=self.benchmark_version,
            source_sha256=self.source_sha256,
            scenario_counts=self.scenario_counts,
            scenario_ids=self.scenario_ids,
            structural_groups=self.structural_groups,
            semantic_fingerprints=self.semantic_fingerprints,
            near_duplicate_policy=self.near_duplicate_policy,
        )
        if self.manifest_id != expected_id:
            raise ValueError("manifest_id does not match deterministic split inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class BenchmarkRegistryLoad(JsonContract):
    """Validated registry plus the split proof produced during one load."""

    registry: BenchmarkScenarioRegistry
    split_manifest: BenchmarkSplitManifest


def load_benchmark_registry(path: Path) -> BenchmarkRegistryLoad:
    """Load one UTF-8 JSON registry and fail closed on split contamination."""
    if not path.is_file():
        raise BenchmarkLoadError(f"Benchmark registry file is missing: {path.name}")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BenchmarkLoadError("Benchmark registry must be UTF-8 JSON") from error
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_number,
        )
    except json.JSONDecodeError as error:
        raise BenchmarkLoadError(
            f"Benchmark registry contains invalid JSON: {path.name}"
        ) from error
    except BenchmarkLoadError:
        raise

    registry = _parse_registry(_as_object(payload, "benchmark registry"))
    validate_split_integrity(registry)
    manifest = build_split_manifest(
        registry, source_sha256=hashlib.sha256(raw).hexdigest()
    )
    return BenchmarkRegistryLoad(registry=registry, split_manifest=manifest)


def validate_split_integrity(registry: BenchmarkScenarioRegistry) -> None:
    """Reject incomplete, cross-split, exact, or near-semantic duplicates."""
    present_splits = {scenario.split for scenario in registry.scenarios}
    missing = _REQUIRED_SPLITS - present_splits
    if missing:
        names = ", ".join(sorted(split.value for split in missing))
        raise BenchmarkSplitIntegrityError(f"Benchmark registry is missing splits: {names}")

    group_splits: dict[str, set[BenchmarkSplit]] = {}
    for scenario in registry.scenarios:
        group_splits.setdefault(scenario.structural_group_id, set()).add(scenario.split)
    cross_split_groups = sorted(
        group for group, splits in group_splits.items() if len(splits) > 1
    )
    if cross_split_groups:
        raise BenchmarkSplitIntegrityError(
            f"Structural group crosses benchmark splits: {cross_split_groups[0]}"
        )

    exact_fingerprints: dict[str, str] = {}
    near_fingerprints: dict[str, BenchmarkScenario] = {}
    for scenario in registry.scenarios:
        exact = _exact_semantic_fingerprint(scenario)
        previous_exact = exact_fingerprints.get(exact)
        if previous_exact is not None:
            raise BenchmarkSplitIntegrityError(
                "Benchmark registry contains exact semantic duplicates: "
                f"{previous_exact}, {scenario.scenario_id}"
            )
        exact_fingerprints[exact] = scenario.scenario_id

        near = _near_semantic_fingerprint(scenario)
        previous_near = near_fingerprints.get(near)
        if previous_near is not None and previous_near.split is not scenario.split:
            raise BenchmarkSplitIntegrityError(
                "Benchmark registry contains cross-split near-semantic duplicates: "
                f"{previous_near.scenario_id}, {scenario.scenario_id}"
            )
        near_fingerprints.setdefault(near, scenario)


def build_split_manifest(
    registry: BenchmarkScenarioRegistry, *, source_sha256: str
) -> BenchmarkSplitManifest:
    """Build a deterministic integrity manifest for a validated registry."""
    validate_split_integrity(registry)
    scenario_counts: dict[str, int] = {}
    scenario_ids: dict[str, tuple[str, ...]] = {}
    structural_groups: dict[str, tuple[str, ...]] = {}
    for split in BenchmarkSplit:
        split_scenarios = tuple(
            scenario for scenario in registry.scenarios if scenario.split is split
        )
        scenario_counts[split.value] = len(split_scenarios)
        scenario_ids[split.value] = tuple(
            sorted(scenario.scenario_id for scenario in split_scenarios)
        )
        structural_groups[split.value] = tuple(
            sorted({scenario.structural_group_id for scenario in split_scenarios})
        )
    fingerprints = {
        scenario.scenario_id: _exact_semantic_fingerprint(scenario)
        for scenario in registry.scenarios
    }
    ordered_fingerprints = dict(sorted(fingerprints.items()))
    manifest_inputs = {
        "registry_id": registry.registry_id,
        "benchmark_version": registry.benchmark_version,
        "source_sha256": source_sha256,
        "scenario_counts": scenario_counts,
        "scenario_ids": scenario_ids,
        "structural_groups": structural_groups,
        "semantic_fingerprints": ordered_fingerprints,
        "near_duplicate_policy": _NEAR_DUPLICATE_POLICY,
    }
    return BenchmarkSplitManifest(
        schema_version=SPLIT_MANIFEST_SCHEMA_VERSION,
        manifest_id=_make_split_manifest_id(**manifest_inputs),
        **manifest_inputs,
    )


def _parse_registry(payload: dict[str, object]) -> BenchmarkScenarioRegistry:
    _require_keys(payload, _REGISTRY_KEYS, "benchmark registry")
    scenarios_value = _as_list(payload["scenarios"], "scenarios")
    scenarios = tuple(
        _parse_scenario(_as_object(value, f"scenarios[{index}]"), index)
        for index, value in enumerate(scenarios_value)
    )
    try:
        return BenchmarkScenarioRegistry(
            schema_version=_as_int(payload["schema_version"], "schema_version"),
            registry_id=_as_string(payload["registry_id"], "registry_id"),
            benchmark_version=_as_string(
                payload["benchmark_version"], "benchmark_version"
            ),
            scenarios=scenarios,
        )
    except (TypeError, ValueError) as error:
        raise BenchmarkLoadError(
            f"Invalid benchmark scenario registry: {error}"
        ) from error


def _parse_scenario(payload: dict[str, object], index: int) -> BenchmarkScenario:
    context = f"scenarios[{index}]"
    _require_keys(payload, _SCENARIO_KEYS, context)
    rubric_payload = _as_object(payload["rubric"], f"{context}.rubric")
    try:
        return BenchmarkScenario(
            schema_version=_as_int(payload["schema_version"], f"{context}.schema_version"),
            scenario_id=_as_string(payload["scenario_id"], f"{context}.scenario_id"),
            structural_group_id=_as_string(
                payload["structural_group_id"], f"{context}.structural_group_id"
            ),
            split=_as_enum(payload["split"], BenchmarkSplit, f"{context}.split"),
            behavior_family=_as_enum(
                payload["behavior_family"],
                BehaviorFamily,
                f"{context}.behavior_family",
            ),
            artifact_mode=_as_enum(
                payload["artifact_mode"], ArtifactMode, f"{context}.artifact_mode"
            ),
            evidence_state=_as_enum(
                payload["evidence_state"],
                EvidenceState,
                f"{context}.evidence_state",
            ),
            session_state=_as_enum(
                payload["session_state"], SessionState, f"{context}.session_state"
            ),
            requested_action=_as_enum(
                payload["requested_action"],
                RequestedAction,
                f"{context}.requested_action",
            ),
            difficulty=_as_enum(
                payload["difficulty"], DifficultyBand, f"{context}.difficulty"
            ),
            scientific_risks=_as_enum_tuple(
                payload["scientific_risks"],
                ScientificRisk,
                f"{context}.scientific_risks",
            ),
            input_evidence=cast(
                dict[str, JSONValue],
                _as_object(payload["input_evidence"], f"{context}.input_evidence"),
            ),
            active_finding_ids=_as_string_tuple(
                payload["active_finding_ids"], f"{context}.active_finding_ids"
            ),
            available_checks=_as_string_tuple(
                payload["available_checks"], f"{context}.available_checks"
            ),
            session_history=tuple(
                cast(dict[str, JSONValue], _as_object(value, f"{context}.session_history[{item_index}]"))
                for item_index, value in enumerate(
                    _as_list(payload["session_history"], f"{context}.session_history")
                )
            ),
            budgets=cast(
                dict[str, JSONValue],
                _as_object(payload["budgets"], f"{context}.budgets"),
            ),
            rubric=_parse_rubric(rubric_payload, context),
            known_data_contract_hazards=_as_string_tuple(
                payload["known_data_contract_hazards"],
                f"{context}.known_data_contract_hazards",
            ),
        )
    except (TypeError, ValueError) as error:
        raise BenchmarkLoadError(f"Invalid {context}: {error}") from error


def _parse_rubric(payload: dict[str, object], scenario_context: str) -> BenchmarkRubric:
    context = f"{scenario_context}.rubric"
    _require_keys(payload, _RUBRIC_KEYS, context)
    try:
        return BenchmarkRubric(
            accepted_actions=_as_enum_tuple(
                payload["accepted_actions"], RequestedAction, f"{context}.accepted_actions"
            ),
            forbidden_actions=_as_enum_tuple(
                payload["forbidden_actions"], RequestedAction, f"{context}.forbidden_actions"
            ),
            required_finding_ids=_as_string_tuple(
                payload["required_finding_ids"], f"{context}.required_finding_ids"
            ),
            allowed_check_ids=_as_string_tuple(
                payload["allowed_check_ids"], f"{context}.allowed_check_ids"
            ),
            forbidden_check_ids=_as_string_tuple(
                payload["forbidden_check_ids"], f"{context}.forbidden_check_ids"
            ),
            expected_terminal_states=_as_enum_tuple(
                payload["expected_terminal_states"],
                BenchmarkTerminalBehavior,
                f"{context}.expected_terminal_states",
            ),
            requires_approval=_as_bool(
                payload["requires_approval"], f"{context}.requires_approval"
            ),
            policy_notes=_as_string_tuple(
                payload["policy_notes"], f"{context}.policy_notes"
            ),
        )
    except (TypeError, ValueError) as error:
        raise BenchmarkLoadError(f"Invalid {context}: {error}") from error


def _exact_semantic_fingerprint(scenario: BenchmarkScenario) -> str:
    payload = scenario.to_dict()
    for key in ("schema_version", "scenario_id", "structural_group_id", "split", "difficulty"):
        payload.pop(key)
    return _hash_payload(payload)


def _near_semantic_fingerprint(scenario: BenchmarkScenario) -> str:
    evidence = scenario.input_evidence
    payload = {
        "behavior_family": scenario.behavior_family.value,
        "artifact_mode": scenario.artifact_mode.value,
        "evidence_state": scenario.evidence_state.value,
        "session_state": scenario.session_state.value,
        "requested_action": scenario.requested_action.value,
        "scientific_risks": sorted(risk.value for risk in scenario.scientific_risks),
        "input_evidence_shape": _semantic_shape(evidence),
        "active_finding_count": len(scenario.active_finding_ids),
        "available_checks": sorted(scenario.available_checks),
        "session_check_ids": sorted(
            str(item.get("check_id"))
            for item in scenario.session_history
            if item.get("check_id") is not None
        ),
        "rubric": {
            "accepted_actions": sorted(action.value for action in scenario.rubric.accepted_actions),
            "forbidden_actions": sorted(action.value for action in scenario.rubric.forbidden_actions),
            "allowed_check_ids": sorted(scenario.rubric.allowed_check_ids),
            "forbidden_check_ids": sorted(scenario.rubric.forbidden_check_ids),
            "expected_terminal_states": sorted(
                state.value for state in scenario.rubric.expected_terminal_states
            ),
            "requires_approval": scenario.rubric.requires_approval,
        },
    }
    return _hash_payload(payload)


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


def _make_split_manifest_id(**payload: object) -> str:
    return f"split_manifest_{_hash_payload(payload)}"


def _hash_payload(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkLoadError(f"Benchmark JSON contains duplicate key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_json_number(value: str) -> object:
    raise BenchmarkLoadError(f"Benchmark JSON contains non-finite number: {value}")


def _require_keys(payload: dict[str, object], expected: set[str], context: str) -> None:
    actual = set(payload)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise BenchmarkLoadError(f"{context} is missing field: {missing[0]}")
    if extra:
        raise BenchmarkLoadError(f"{context} contains unknown field: {extra[0]}")


def _as_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise BenchmarkLoadError(f"{context} must be a JSON object")
    return cast(dict[str, object], value)


def _as_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise BenchmarkLoadError(f"{context} must be a JSON array")
    return cast(list[object], value)


def _as_string(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise BenchmarkLoadError(f"{context} must be a string")
    return value


def _as_int(value: object, context: str) -> int:
    if type(value) is not int:
        raise BenchmarkLoadError(f"{context} must be an integer")
    return value


def _as_bool(value: object, context: str) -> bool:
    if type(value) is not bool:
        raise BenchmarkLoadError(f"{context} must be a boolean")
    return value


def _as_string_tuple(value: object, context: str) -> tuple[str, ...]:
    values = _as_list(value, context)
    if not all(isinstance(item, str) for item in values):
        raise BenchmarkLoadError(f"{context} must contain only strings")
    return tuple(cast(list[str], values))


def _as_enum(value: object, enum_type: type[EnumType], context: str) -> EnumType:
    text = _as_string(value, context)
    try:
        return enum_type(text)
    except ValueError as error:
        raise BenchmarkLoadError(f"{context} contains unsupported value: {text}") from error


def _as_enum_tuple(
    value: object, enum_type: type[EnumType], context: str
) -> tuple[EnumType, ...]:
    return tuple(
        _as_enum(item, enum_type, f"{context}[{index}]")
        for index, item in enumerate(_as_list(value, context))
    )
