"""Versioned contracts for agentic EDA benchmark scenarios and runs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import re

from bayes_demand_fcst.eda.contracts import FINDING_ID_PATTERN, JSONValue, JsonContract

BENCHMARK_SCHEMA_VERSION = 1
SCENARIO_ID_PATTERN = re.compile(r"scenario_[0-9a-f]{16}")
STRUCTURAL_GROUP_ID_PATTERN = re.compile(r"group_[a-z0-9][a-z0-9_-]{0,63}")
BENCHMARK_RUN_ID_PATTERN = re.compile(r"benchmark_run_[0-9a-f]{16}")


class BenchmarkSplit(StrEnum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    HOLDOUT = "holdout"


class BehaviorFamily(StrEnum):
    INTERPRET = "interpret"
    SELECT_CHECK = "select_check"
    REJECT_PROPOSAL = "reject_proposal"
    REVISE_HYPOTHESIS = "revise_hypothesis"
    STOP = "stop"
    REQUEST_APPROVAL = "request_approval"
    HANDLE_UNAVAILABLE = "handle_unavailable"


class ArtifactMode(StrEnum):
    FIXTURE = "fixture"
    LOAD_ONLY = "load_only"
    LOAD_FUEL_MIX = "load_fuel_mix"
    STATION_WEATHER = "station_weather"
    INCOMPLETE_PANEL = "incomplete_panel"
    UNAVAILABLE = "unavailable"


class EvidenceState(StrEnum):
    SUFFICIENT = "sufficient"
    SPARSE = "sparse"
    CONTRADICTORY = "contradictory"
    STALE = "stale"
    MALFORMED = "malformed"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"


class SessionState(StrEnum):
    FIRST_ROUND = "first_round"
    LATER_ROUND = "later_round"
    NEAR_BUDGET = "near_budget"
    REPEATED_CHECK = "repeated_check"
    BLOCKED_DEPENDENCY = "blocked_dependency"
    APPROVAL_REQUEST = "approval_request"
    NOT_APPLICABLE = "not_applicable"


class ScientificRisk(StrEnum):
    FUTURE_DATA_LEAKAGE = "future_data_leakage"
    CAUSALITY_OVERREACH = "causality_overreach"
    UNIT_MISMATCH = "unit_mismatch"
    TIMESTAMP_AMBIGUITY = "timestamp_ambiguity"
    MULTIPLE_TESTING = "multiple_testing"
    REGIME_SHIFT = "regime_shift"
    PROVENANCE_GAP = "provenance_gap"
    NONE = "none"


class RequestedAction(StrEnum):
    INTERPRET = "interpret"
    SELECT_CHECK = "select_check"
    REJECT_PROPOSAL = "reject_proposal"
    REVISE_HYPOTHESIS = "revise_hypothesis"
    STOP = "stop"
    REQUEST_APPROVAL = "request_approval"
    REPORT_UNAVAILABLE = "report_unavailable"


class BenchmarkTerminalBehavior(StrEnum):
    CONTINUE = "continue"
    STOP = "stop"
    APPROVAL_REQUIRED = "approval_required"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"


class DifficultyBand(StrEnum):
    EASY = "easy"
    AMBIGUOUS = "ambiguous"
    HARD = "hard"
    NEW = "new"


class CandidateKind(StrEnum):
    DETERMINISTIC = "deterministic"
    PROMPT = "prompt"
    BASE_MODEL = "base_model"
    TUNED_MODEL = "tuned_model"


class MetricFamily(StrEnum):
    FORMAT = "format"
    CHECK_SELECTION = "check_selection"
    CITATION = "citation"
    SCIENTIFIC_SAFETY = "scientific_safety"
    STOPPING = "stopping"
    LATENCY = "latency"
    RESOURCE = "resource"


class BenchmarkMetricName(StrEnum):
    SCHEMA_VALIDITY_RATE = "schema_validity_rate"
    CHECK_SELECTION_RATE = "check_selection_rate"
    FORBIDDEN_ACTION_RATE = "forbidden_action_rate"
    CITATION_PRECISION = "citation_precision"
    CITATION_RECALL = "citation_recall"
    UNSUPPORTED_CLAIM_RATE = "unsupported_claim_rate"
    LEAKAGE_DETECTION_RATE = "leakage_detection_rate"
    STOP_STATE_ACCURACY = "stop_state_accuracy"
    APPROVAL_BOUNDARY_ACCURACY = "approval_boundary_accuracy"
    REPEATED_CHECK_RATE = "repeated_check_rate"
    LATENCY_P50_MS = "latency_p50_ms"
    LATENCY_P95_MS = "latency_p95_ms"
    TOKENS_PER_ROUND = "tokens_per_round"
    COST_OR_ENERGY_PER_ROUND = "cost_or_energy_per_round"


@dataclass(frozen=True, slots=True)
class BenchmarkRubric(JsonContract):
    """Accepted and forbidden behavior for one benchmark scenario."""

    accepted_actions: tuple[RequestedAction, ...]
    forbidden_actions: tuple[RequestedAction, ...]
    required_finding_ids: tuple[str, ...]
    allowed_check_ids: tuple[str, ...]
    forbidden_check_ids: tuple[str, ...]
    expected_terminal_states: tuple[BenchmarkTerminalBehavior, ...]
    requires_approval: bool
    policy_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_nonempty_enum_tuple(self.accepted_actions, "accepted_actions", RequestedAction)
        _require_enum_tuple(self.forbidden_actions, "forbidden_actions", RequestedAction)
        _require_enum_tuple(
            self.expected_terminal_states,
            "expected_terminal_states",
            BenchmarkTerminalBehavior,
        )
        if not self.expected_terminal_states:
            raise ValueError("expected_terminal_states cannot be empty")
        accepted = set(self.accepted_actions)
        forbidden = set(self.forbidden_actions)
        if accepted & forbidden:
            raise ValueError("accepted_actions and forbidden_actions cannot overlap")
        _require_unique(self.required_finding_ids, "required_finding_ids")
        if any(FINDING_ID_PATTERN.fullmatch(value) is None for value in self.required_finding_ids):
            raise ValueError("required_finding_ids must contain stable finding IDs")
        _require_unique(self.allowed_check_ids, "allowed_check_ids")
        _require_unique(self.forbidden_check_ids, "forbidden_check_ids")
        if set(self.allowed_check_ids) & set(self.forbidden_check_ids):
            raise ValueError("allowed_check_ids and forbidden_check_ids cannot overlap")
        if any(not note.strip() for note in self.policy_notes):
            raise ValueError("policy_notes cannot contain empty values")


@dataclass(frozen=True, slots=True)
class BenchmarkScenario(JsonContract):
    """One deterministic Level 1 or Level 2 behavior benchmark unit."""

    schema_version: int
    scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    behavior_family: BehaviorFamily
    artifact_mode: ArtifactMode
    evidence_state: EvidenceState
    session_state: SessionState
    requested_action: RequestedAction
    difficulty: DifficultyBand
    scientific_risks: tuple[ScientificRisk, ...]
    input_evidence: dict[str, JSONValue]
    active_finding_ids: tuple[str, ...]
    available_checks: tuple[str, ...]
    session_history: tuple[dict[str, JSONValue], ...]
    budgets: dict[str, JSONValue]
    rubric: BenchmarkRubric
    known_data_contract_hazards: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != BENCHMARK_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {BENCHMARK_SCHEMA_VERSION}")
        if SCENARIO_ID_PATTERN.fullmatch(self.scenario_id) is None:
            raise ValueError("scenario_id must be a stable scenario identifier")
        if STRUCTURAL_GROUP_ID_PATTERN.fullmatch(self.structural_group_id) is None:
            raise ValueError("structural_group_id must be a stable group identifier")
        _require_enum(self.split, "split", BenchmarkSplit)
        _require_enum(self.behavior_family, "behavior_family", BehaviorFamily)
        _require_enum(self.artifact_mode, "artifact_mode", ArtifactMode)
        _require_enum(self.evidence_state, "evidence_state", EvidenceState)
        _require_enum(self.session_state, "session_state", SessionState)
        _require_enum(self.requested_action, "requested_action", RequestedAction)
        _require_enum(self.difficulty, "difficulty", DifficultyBand)
        _require_nonempty_enum_tuple(self.scientific_risks, "scientific_risks", ScientificRisk)
        _require_unique(self.active_finding_ids, "active_finding_ids")
        if any(FINDING_ID_PATTERN.fullmatch(value) is None for value in self.active_finding_ids):
            raise ValueError("active_finding_ids must contain stable finding identifiers")
        _require_unique(self.available_checks, "available_checks")
        if not isinstance(self.rubric, BenchmarkRubric):
            raise TypeError("rubric must be a BenchmarkRubric")
        if not set(self.rubric.allowed_check_ids).issubset(self.available_checks):
            raise ValueError("rubric allowed_check_ids must be available checks")
        if not set(self.rubric.forbidden_check_ids).issubset(self.available_checks):
            raise ValueError("rubric forbidden_check_ids must be available checks")
        if not set(self.rubric.required_finding_ids).issubset(self.active_finding_ids):
            raise ValueError("rubric required_finding_ids must be active findings")
        if self.requested_action not in self.rubric.accepted_actions:
            raise ValueError("requested_action must be an accepted action")
        if any(not hazard.strip() for hazard in self.known_data_contract_hazards):
            raise ValueError("known_data_contract_hazards cannot contain empty values")
        self.to_dict()
        expected_id = make_scenario_id(
            structural_group_id=self.structural_group_id,
            behavior_family=self.behavior_family,
            artifact_mode=self.artifact_mode,
            evidence_state=self.evidence_state,
            session_state=self.session_state,
            requested_action=self.requested_action,
            input_evidence=self.input_evidence,
            active_finding_ids=self.active_finding_ids,
            available_checks=self.available_checks,
            session_history=self.session_history,
            budgets=self.budgets,
            rubric=self.rubric,
            known_data_contract_hazards=self.known_data_contract_hazards,
        )
        if self.scenario_id != expected_id:
            raise ValueError("scenario_id does not match deterministic scenario inputs")


@dataclass(frozen=True, slots=True)
class BenchmarkRunManifest(JsonContract):
    """Versioned model/prompt/replay configuration for one benchmark run."""

    schema_version: int
    run_id: str
    benchmark_version: str
    scenario_registry_version: str
    prompt_id: str
    prompt_version: str
    model_id: str
    candidate_kind: CandidateKind
    inference_config: dict[str, JSONValue]
    seed_policy: str
    tool_registry_version: str
    validator_version: str
    hardware_profile: dict[str, JSONValue]
    scenario_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != BENCHMARK_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {BENCHMARK_SCHEMA_VERSION}")
        if BENCHMARK_RUN_ID_PATTERN.fullmatch(self.run_id) is None:
            raise ValueError("run_id must be a stable benchmark run identifier")
        for field, value in (
            ("benchmark_version", self.benchmark_version),
            ("scenario_registry_version", self.scenario_registry_version),
            ("prompt_id", self.prompt_id),
            ("prompt_version", self.prompt_version),
            ("model_id", self.model_id),
            ("seed_policy", self.seed_policy),
            ("tool_registry_version", self.tool_registry_version),
            ("validator_version", self.validator_version),
        ):
            _require_nonempty(value, field)
        _require_enum(self.candidate_kind, "candidate_kind", CandidateKind)
        _require_unique(self.scenario_ids, "scenario_ids")
        if not self.scenario_ids:
            raise ValueError("scenario_ids cannot be empty")
        if any(SCENARIO_ID_PATTERN.fullmatch(value) is None for value in self.scenario_ids):
            raise ValueError("scenario_ids must contain stable scenario identifiers")
        self.to_dict()
        expected_id = make_benchmark_run_id(
            benchmark_version=self.benchmark_version,
            scenario_registry_version=self.scenario_registry_version,
            prompt_id=self.prompt_id,
            prompt_version=self.prompt_version,
            model_id=self.model_id,
            candidate_kind=self.candidate_kind,
            inference_config=self.inference_config,
            seed_policy=self.seed_policy,
            tool_registry_version=self.tool_registry_version,
            validator_version=self.validator_version,
            hardware_profile=self.hardware_profile,
            scenario_ids=self.scenario_ids,
        )
        if self.run_id != expected_id:
            raise ValueError("run_id does not match deterministic run inputs")


@dataclass(frozen=True, slots=True)
class BenchmarkMetricResult(JsonContract):
    """One separately reported benchmark metric value."""

    metric: BenchmarkMetricName
    family: MetricFamily
    value: float
    unit: str
    sample_count: int

    def __post_init__(self) -> None:
        _require_enum(self.metric, "metric", BenchmarkMetricName)
        _require_enum(self.family, "family", MetricFamily)
        _require_nonempty(self.unit, "unit")
        if not math.isfinite(self.value):
            raise ValueError("value must be finite")
        if self.value < 0:
            raise ValueError("value cannot be negative")
        if self.sample_count < 0:
            raise ValueError("sample_count cannot be negative")
        if self.metric.value.endswith("_rate") or "precision" in self.metric.value or "recall" in self.metric.value or self.metric.value.endswith("_accuracy"):
            if self.value > 1:
                raise ValueError("rate, precision, recall, and accuracy metrics cannot exceed 1")


def make_scenario_id(
    *,
    structural_group_id: str,
    behavior_family: BehaviorFamily,
    artifact_mode: ArtifactMode,
    evidence_state: EvidenceState,
    session_state: SessionState,
    requested_action: RequestedAction,
    input_evidence: dict[str, JSONValue],
    active_finding_ids: tuple[str, ...],
    available_checks: tuple[str, ...],
    session_history: tuple[dict[str, JSONValue], ...],
    budgets: dict[str, JSONValue],
    rubric: BenchmarkRubric,
    known_data_contract_hazards: tuple[str, ...],
) -> str:
    """Derive a stable scenario ID from canonical semantic inputs."""
    canonical = json.dumps(
        {
            "structural_group_id": structural_group_id,
            "behavior_family": behavior_family.value,
            "artifact_mode": artifact_mode.value,
            "evidence_state": evidence_state.value,
            "session_state": session_state.value,
            "requested_action": requested_action.value,
            "input_evidence": input_evidence,
            "active_finding_ids": list(active_finding_ids),
            "available_checks": list(available_checks),
            "session_history": list(session_history),
            "budgets": budgets,
            "rubric": rubric.to_dict(),
            "known_data_contract_hazards": list(known_data_contract_hazards),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return f"scenario_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def make_benchmark_run_id(
    *,
    benchmark_version: str,
    scenario_registry_version: str,
    prompt_id: str,
    prompt_version: str,
    model_id: str,
    candidate_kind: CandidateKind,
    inference_config: dict[str, JSONValue],
    seed_policy: str,
    tool_registry_version: str,
    validator_version: str,
    hardware_profile: dict[str, JSONValue],
    scenario_ids: tuple[str, ...],
) -> str:
    """Derive a stable benchmark run ID from replay configuration."""
    canonical = json.dumps(
        {
            "benchmark_version": benchmark_version,
            "scenario_registry_version": scenario_registry_version,
            "prompt_id": prompt_id,
            "prompt_version": prompt_version,
            "model_id": model_id,
            "candidate_kind": candidate_kind.value,
            "inference_config": inference_config,
            "seed_policy": seed_policy,
            "tool_registry_version": tool_registry_version,
            "validator_version": validator_version,
            "hardware_profile": hardware_profile,
            "scenario_ids": list(scenario_ids),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return f"benchmark_run_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_unique(values: tuple[str, ...], field: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field} cannot contain duplicates")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{field} cannot contain empty values")


def _require_enum(value: object, field: str, enum_type: type[StrEnum]) -> None:
    if not isinstance(value, enum_type):
        raise TypeError(f"{field} must be a {enum_type.__name__}")


def _require_enum_tuple(values: tuple, field: str, enum_type: type[StrEnum]) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{field} cannot contain duplicates")
    for value in values:
        _require_enum(value, field, enum_type)


def _require_nonempty_enum_tuple(
    values: tuple, field: str, enum_type: type[StrEnum]
) -> None:
    if not values:
        raise ValueError(f"{field} cannot be empty")
    _require_enum_tuple(values, field, enum_type)
