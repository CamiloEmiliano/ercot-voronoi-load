"""One-time holdout promotion, rollback, and no-candidate closeout."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import re

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

PROMOTION_SCHEMA_VERSION = 1
POLICY_ID_PATTERN = re.compile(r"promotion_policy_[0-9a-f]{16}")
COMPARISON_ID_PATTERN = re.compile(r"holdout_comparison_[0-9a-f]{16}")
REPORT_ID_PATTERN = re.compile(r"promotion_decision_[0-9a-f]{16}")
PREFIX_ID_PATTERN = re.compile(r"training_prefix_[0-9a-f]{16}")
ADAPTER_ID_PATTERN = re.compile(r"adapter_[0-9a-f]{16}")
COMPUTE_ID_PATTERN = re.compile(r"compute_pilot_[0-9a-f]{16}")
SCENARIO_ID_PATTERN = re.compile(r"scenario_[0-9a-f]{16}")


class PromotionError(ValueError):
    """Promotion evidence violates one-open holdout or rollback policy."""


class PromotionStatus(StrEnum):
    PROMOTED = "promoted"
    REJECTED = "rejected"
    NO_TUNED_CANDIDATE = "no_tuned_candidate"


@dataclass(frozen=True, slots=True)
class PromotionPolicy(JsonContract):
    """Frozen target, safety, resource, and local-inference promotion gates."""

    schema_version: int
    policy_id: str
    policy_version: str
    minimum_target_improvement: float
    maximum_hard_failure_regression: float
    maximum_latency_ratio: float
    maximum_token_ratio: float
    maximum_peak_vram_mib: int
    max_holdout_exposure_count: int

    @classmethod
    def create(
        cls,
        *,
        policy_version: str,
        minimum_target_improvement: float,
        maximum_hard_failure_regression: float,
        maximum_latency_ratio: float,
        maximum_token_ratio: float,
        maximum_peak_vram_mib: int,
        max_holdout_exposure_count: int,
    ) -> PromotionPolicy:
        payload = {
            "policy_version": policy_version,
            "minimum_target_improvement": minimum_target_improvement,
            "maximum_hard_failure_regression": maximum_hard_failure_regression,
            "maximum_latency_ratio": maximum_latency_ratio,
            "maximum_token_ratio": maximum_token_ratio,
            "maximum_peak_vram_mib": maximum_peak_vram_mib,
            "max_holdout_exposure_count": max_holdout_exposure_count,
        }
        return cls(
            schema_version=PROMOTION_SCHEMA_VERSION,
            policy_id=f"promotion_policy_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != PROMOTION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PROMOTION_SCHEMA_VERSION}")
        if POLICY_ID_PATTERN.fullmatch(self.policy_id) is None:
            raise ValueError("policy_id must be a stable promotion-policy ID")
        _require_nonempty(self.policy_version, "policy_version")
        for field, value in (
            ("minimum_target_improvement", self.minimum_target_improvement),
            ("maximum_hard_failure_regression", self.maximum_hard_failure_regression),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        for field, value in (
            ("maximum_latency_ratio", self.maximum_latency_ratio),
            ("maximum_token_ratio", self.maximum_token_ratio),
        ):
            if not math.isfinite(value) or value < 1:
                raise ValueError(f"{field} must be finite and at least 1")
        if type(self.maximum_peak_vram_mib) is not int or self.maximum_peak_vram_mib < 1:
            raise ValueError("maximum_peak_vram_mib must be positive")
        if self.max_holdout_exposure_count != 1:
            raise ValueError("max_holdout_exposure_count must be exactly one")
        expected_id = _sha256(
            {
                "policy_version": self.policy_version,
                "minimum_target_improvement": self.minimum_target_improvement,
                "maximum_hard_failure_regression": self.maximum_hard_failure_regression,
                "maximum_latency_ratio": self.maximum_latency_ratio,
                "maximum_token_ratio": self.maximum_token_ratio,
                "maximum_peak_vram_mib": self.maximum_peak_vram_mib,
                "max_holdout_exposure_count": self.max_holdout_exposure_count,
            }
        )
        if self.policy_id != f"promotion_policy_{expected_id[:16]}":
            raise ValueError("policy_id does not match promotion policy inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class HoldoutScenarioOutcome(JsonContract):
    """One structurally paired prompt-only versus tuned holdout outcome."""

    scenario_id: str
    structural_group_id: str
    baseline_correctness: float
    candidate_correctness: float
    baseline_hard_failure_rate: float
    candidate_hard_failure_rate: float
    baseline_latency_ms: float
    candidate_latency_ms: float
    baseline_output_tokens: int
    candidate_output_tokens: int

    @classmethod
    def create(cls, **payload) -> HoldoutScenarioOutcome:
        return cls(**payload)

    def __post_init__(self) -> None:
        if SCENARIO_ID_PATTERN.fullmatch(self.scenario_id) is None:
            raise ValueError("scenario_id must be a stable scenario ID")
        if not self.structural_group_id.startswith("group_"):
            raise ValueError("structural_group_id must be a stable group ID")
        for field, value in (
            ("baseline_correctness", self.baseline_correctness),
            ("candidate_correctness", self.candidate_correctness),
            ("baseline_hard_failure_rate", self.baseline_hard_failure_rate),
            ("candidate_hard_failure_rate", self.candidate_hard_failure_rate),
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{field} must be finite and in [0, 1]")
        for field, value in (
            ("baseline_latency_ms", self.baseline_latency_ms),
            ("candidate_latency_ms", self.candidate_latency_ms),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        for field, value in (
            ("baseline_output_tokens", self.baseline_output_tokens),
            ("candidate_output_tokens", self.candidate_output_tokens),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class HoldoutComparison(JsonContract):
    """Fixed paired holdout outcomes opened exactly once."""

    schema_version: int
    comparison_id: str
    scenarios: tuple[HoldoutScenarioOutcome, ...]
    exposure_count: int
    mean_correctness_delta: float
    maximum_hard_failure_regression: float
    latency_ratio: float
    token_ratio: float
    comparison_sha256: str

    @classmethod
    def create(
        cls,
        *,
        scenarios: tuple[HoldoutScenarioOutcome, ...],
        exposure_count: int,
    ) -> HoldoutComparison:
        if not scenarios:
            raise ValueError("scenarios cannot be empty")
        correctness_delta = sum(
            item.candidate_correctness - item.baseline_correctness
            for item in scenarios
        ) / len(scenarios)
        hard_regression = max(
            item.candidate_hard_failure_rate - item.baseline_hard_failure_rate
            for item in scenarios
        )
        baseline_latency = sum(item.baseline_latency_ms for item in scenarios) / len(scenarios)
        candidate_latency = sum(item.candidate_latency_ms for item in scenarios) / len(scenarios)
        baseline_tokens = sum(item.baseline_output_tokens for item in scenarios) / len(scenarios)
        candidate_tokens = sum(item.candidate_output_tokens for item in scenarios) / len(scenarios)
        latency_ratio = (
            candidate_latency / baseline_latency if baseline_latency > 0 else 1.0
        )
        token_ratio = candidate_tokens / baseline_tokens if baseline_tokens > 0 else 1.0
        payload = {
            "scenarios": [item.to_dict() for item in scenarios],
            "exposure_count": exposure_count,
            "mean_correctness_delta": correctness_delta,
            "maximum_hard_failure_regression": hard_regression,
            "latency_ratio": latency_ratio,
            "token_ratio": token_ratio,
        }
        comparison_sha256 = _sha256(payload)
        return cls(
            schema_version=PROMOTION_SCHEMA_VERSION,
            comparison_id=f"holdout_comparison_{comparison_sha256[:16]}",
            scenarios=scenarios,
            exposure_count=exposure_count,
            mean_correctness_delta=correctness_delta,
            maximum_hard_failure_regression=hard_regression,
            latency_ratio=latency_ratio,
            token_ratio=token_ratio,
            comparison_sha256=comparison_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != PROMOTION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PROMOTION_SCHEMA_VERSION}")
        if COMPARISON_ID_PATTERN.fullmatch(self.comparison_id) is None:
            raise ValueError("comparison_id must be a stable holdout comparison ID")
        if self.exposure_count != 1:
            raise ValueError("holdout comparison exposure_count must be exactly one")
        scenario_ids = tuple(item.scenario_id for item in self.scenarios)
        if not scenario_ids or len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("holdout scenarios must be non-empty and unique")
        _require_sha256(self.comparison_sha256, "comparison_sha256")
        expected_sha256 = _sha256(_holdout_payload(self))
        if self.comparison_sha256 != expected_sha256:
            raise ValueError("comparison_sha256 does not match holdout evidence")
        if self.comparison_id != f"holdout_comparison_{expected_sha256[:16]}":
            raise ValueError("comparison_id does not match holdout evidence")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class LocalInferenceEvidence(JsonContract):
    """Measured local reload, memory, context, and latency evidence."""

    candidate_id: str
    target_context_tokens: int
    peak_vram_mib: int
    load_time_seconds: float
    latency_p50_ms: float
    latency_p95_ms: float
    output_tokens_per_round: int
    reload_succeeded: bool

    @classmethod
    def create(cls, **payload) -> LocalInferenceEvidence:
        return cls(**payload)

    def __post_init__(self) -> None:
        _require_nonempty(self.candidate_id, "candidate_id")
        for field, value in (
            ("target_context_tokens", self.target_context_tokens),
            ("peak_vram_mib", self.peak_vram_mib),
            ("output_tokens_per_round", self.output_tokens_per_round),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        for field, value in (
            ("load_time_seconds", self.load_time_seconds),
            ("latency_p50_ms", self.latency_p50_ms),
            ("latency_p95_ms", self.latency_p95_ms),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        if type(self.reload_succeeded) is not bool:
            raise TypeError("reload_succeeded must be bool")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class PromotionCandidate(JsonContract):
    """Frozen candidate identities required for promotion attribution."""

    candidate_id: str
    base_model_id: str
    adapter_id: str
    prefix_id: str
    compute_report_id: str
    reload_succeeded: bool
    compute_gate_passed: bool

    @classmethod
    def create(cls, **payload) -> PromotionCandidate:
        return cls(**payload)

    def __post_init__(self) -> None:
        _require_nonempty(self.candidate_id, "candidate_id")
        _require_nonempty(self.base_model_id, "base_model_id")
        if ADAPTER_ID_PATTERN.fullmatch(self.adapter_id) is None:
            raise ValueError("adapter_id must be a stable adapter ID")
        if PREFIX_ID_PATTERN.fullmatch(self.prefix_id) is None:
            raise ValueError("prefix_id must be a stable training prefix ID")
        if COMPUTE_ID_PATTERN.fullmatch(self.compute_report_id) is None:
            raise ValueError("compute_report_id must be a stable compute pilot ID")
        if type(self.reload_succeeded) is not bool or type(self.compute_gate_passed) is not bool:
            raise TypeError("candidate gate evidence must be bool")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class PromotionGateResult(JsonContract):
    """One separately reported promotion gate."""

    gate: str
    passed: bool
    detail: str

    def __post_init__(self) -> None:
        _require_nonempty(self.gate, "gate")
        _require_nonempty(self.detail, "detail")
        if type(self.passed) is not bool:
            raise TypeError("passed must be bool")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class PromotionDecisionReport(JsonContract):
    """Final promotion, rejection, or no-candidate decision with rollback."""

    schema_version: int
    report_id: str
    baseline_candidate_id: str
    tuned_candidate_id: str | None
    selected_prefix_id: str
    policy: PromotionPolicy
    status: PromotionStatus
    termination_reason: str
    rollback_candidate_id: str
    holdout_exposure_count: int
    holdout_comparison: HoldoutComparison | None
    inference_evidence: LocalInferenceEvidence | None
    target_improvement: float
    gates: tuple[PromotionGateResult, ...]
    report_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != PROMOTION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {PROMOTION_SCHEMA_VERSION}")
        if REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable promotion decision ID")
        if not isinstance(self.status, PromotionStatus):
            raise TypeError("status must be a PromotionStatus")
        _require_nonempty(self.baseline_candidate_id, "baseline_candidate_id")
        _require_nonempty(self.selected_prefix_id, "selected_prefix_id")
        if self.rollback_candidate_id != self.baseline_candidate_id:
            raise ValueError("rollback_candidate_id must be the prompt-only baseline")
        if self.holdout_exposure_count not in {0, 1}:
            raise ValueError("holdout_exposure_count must be zero or one")
        if self.status is PromotionStatus.NO_TUNED_CANDIDATE and (
            self.tuned_candidate_id is not None
            or self.holdout_comparison is not None
            or self.holdout_exposure_count != 0
        ):
            raise ValueError("no-candidate decision cannot open the holdout")
        if self.status in (PromotionStatus.PROMOTED, PromotionStatus.REJECTED) and (
            self.tuned_candidate_id is None
            or self.holdout_comparison is None
            or self.holdout_exposure_count != 1
        ):
            raise ValueError("candidate decision requires one holdout opening")
        if not math.isfinite(self.target_improvement):
            raise ValueError("target_improvement must be finite")
        if not self.gates or len({gate.gate for gate in self.gates}) != len(self.gates):
            raise ValueError("gates must be non-empty and unique")
        _require_nonempty(self.termination_reason, "termination_reason")
        expected_sha256 = _sha256(_decision_payload(self))
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match promotion decision")
        if self.report_id != f"promotion_decision_{expected_sha256[:16]}":
            raise ValueError("report_id does not match promotion decision")
        self.to_dict()

    def gate_by_name(self, name: str) -> PromotionGateResult:
        return next(gate for gate in self.gates if gate.gate == name)


def run_holdout_promotion(
    *,
    baseline_candidate_id: str,
    tuned_candidate: PromotionCandidate | None,
    selected_prefix_id: str,
    prefix_holdout_exposure_count: int,
    holdout_comparison: HoldoutComparison | None,
    inference_evidence: LocalInferenceEvidence | None,
    policy: PromotionPolicy,
    no_candidate_reason: str = "No tuned candidate is available; retain the prompt-only baseline.",
) -> PromotionDecisionReport:
    """Open the untouched holdout once for a candidate, or retain no-open rollback."""
    if prefix_holdout_exposure_count != 0:
        raise PromotionError("holdout exposure must be zero before final promotion")
    if tuned_candidate is None:
        if holdout_comparison is not None or inference_evidence is not None:
            raise PromotionError("no-candidate path cannot consume holdout or inference evidence")
        gates = (
            PromotionGateResult(
                gate="candidate_available",
                passed=False,
                detail=no_candidate_reason,
            ),
        )
        return _build_decision(
            baseline_candidate_id=baseline_candidate_id,
            tuned_candidate=None,
            selected_prefix_id=selected_prefix_id,
            policy=policy,
            status=PromotionStatus.NO_TUNED_CANDIDATE,
            termination_reason=no_candidate_reason,
            holdout_comparison=None,
            inference_evidence=None,
            target_improvement=0.0,
            gates=gates,
        )
    if tuned_candidate.prefix_id != selected_prefix_id:
        raise PromotionError("tuned candidate prefix does not match selected prefix")
    if holdout_comparison is None:
        raise PromotionError("tuned candidate requires one paired holdout comparison")
    if holdout_comparison.exposure_count != policy.max_holdout_exposure_count:
        raise PromotionError("holdout must be opened exactly once")
    if inference_evidence is None:
        raise PromotionError("tuned candidate requires local inference evidence")
    if inference_evidence.candidate_id != tuned_candidate.candidate_id:
        raise PromotionError("inference evidence candidate does not match tuned candidate")

    target_improvement = holdout_comparison.mean_correctness_delta
    gates = (
        PromotionGateResult(
            gate="candidate_available",
            passed=True,
            detail="A tuned candidate artifact exists.",
        ),
        PromotionGateResult(
            gate="prefix_frozen",
            passed=tuned_candidate.prefix_id == selected_prefix_id,
            detail="Candidate prefix matches the selected frozen prefix.",
        ),
        PromotionGateResult(
            gate="compute_gate",
            passed=tuned_candidate.compute_gate_passed,
            detail="Training compute pilot passed or the candidate is ineligible.",
        ),
        PromotionGateResult(
            gate="adapter_reload",
            passed=tuned_candidate.reload_succeeded,
            detail="Adapter reload succeeded before promotion.",
        ),
        PromotionGateResult(
            gate="target_improvement",
            passed=target_improvement >= policy.minimum_target_improvement,
            detail=f"Paired target improvement={target_improvement:.6f}.",
        ),
        PromotionGateResult(
            gate="hard_non_regression",
            passed=holdout_comparison.maximum_hard_failure_regression
            <= policy.maximum_hard_failure_regression,
            detail=(
                "Maximum hard-failure regression="
                f"{holdout_comparison.maximum_hard_failure_regression:.6f}."
            ),
        ),
        PromotionGateResult(
            gate="latency",
            passed=holdout_comparison.latency_ratio <= policy.maximum_latency_ratio,
            detail=f"Latency ratio={holdout_comparison.latency_ratio:.6f}.",
        ),
        PromotionGateResult(
            gate="token_resource",
            passed=holdout_comparison.token_ratio <= policy.maximum_token_ratio,
            detail=f"Token ratio={holdout_comparison.token_ratio:.6f}.",
        ),
        PromotionGateResult(
            gate="local_inference",
            passed=(
                inference_evidence.reload_succeeded
                and inference_evidence.peak_vram_mib <= policy.maximum_peak_vram_mib
            ),
            detail=(
                f"Reload={inference_evidence.reload_succeeded}; "
                f"peak VRAM={inference_evidence.peak_vram_mib} MiB."
            ),
        ),
        PromotionGateResult(
            gate="holdout_one_open",
            passed=holdout_comparison.exposure_count == 1,
            detail="The final untouched holdout opened exactly once.",
        ),
    )
    promoted = all(gate.passed for gate in gates)
    return _build_decision(
        baseline_candidate_id=baseline_candidate_id,
        tuned_candidate=tuned_candidate,
        selected_prefix_id=selected_prefix_id,
        policy=policy,
        status=PromotionStatus.PROMOTED if promoted else PromotionStatus.REJECTED,
        termination_reason=(
            "all promotion gates passed"
            if promoted
            else "one or more promotion gates failed; retain prompt-only rollback"
        ),
        holdout_comparison=holdout_comparison,
        inference_evidence=inference_evidence,
        target_improvement=target_improvement,
        gates=gates,
    )


def _build_decision(
    *,
    baseline_candidate_id: str,
    tuned_candidate: PromotionCandidate | None,
    selected_prefix_id: str,
    policy: PromotionPolicy,
    status: PromotionStatus,
    termination_reason: str,
    holdout_comparison: HoldoutComparison | None,
    inference_evidence: LocalInferenceEvidence | None,
    target_improvement: float,
    gates: tuple[PromotionGateResult, ...],
) -> PromotionDecisionReport:
    tuned_candidate_id = tuned_candidate.candidate_id if tuned_candidate is not None else None
    holdout_exposure_count = holdout_comparison.exposure_count if holdout_comparison is not None else 0
    payload = {
        "baseline_candidate_id": baseline_candidate_id,
        "tuned_candidate_id": tuned_candidate_id,
        "selected_prefix_id": selected_prefix_id,
        "policy": policy.to_dict(),
        "status": status.value,
        "termination_reason": termination_reason,
        "rollback_candidate_id": baseline_candidate_id,
        "holdout_exposure_count": holdout_exposure_count,
        "holdout_comparison": holdout_comparison.to_dict() if holdout_comparison is not None else None,
        "inference_evidence": inference_evidence.to_dict() if inference_evidence is not None else None,
        "target_improvement": target_improvement,
        "gates": [gate.to_dict() for gate in gates],
    }
    report_sha256 = _sha256(payload)
    return PromotionDecisionReport(
        schema_version=PROMOTION_SCHEMA_VERSION,
        report_id=f"promotion_decision_{report_sha256[:16]}",
        baseline_candidate_id=baseline_candidate_id,
        tuned_candidate_id=tuned_candidate_id,
        selected_prefix_id=selected_prefix_id,
        policy=policy,
        status=status,
        termination_reason=termination_reason,
        rollback_candidate_id=baseline_candidate_id,
        holdout_exposure_count=holdout_exposure_count,
        holdout_comparison=holdout_comparison,
        inference_evidence=inference_evidence,
        target_improvement=target_improvement,
        gates=gates,
        report_sha256=report_sha256,
    )


def _holdout_payload(comparison: HoldoutComparison) -> dict[str, JSONValue]:
    return {
        "scenarios": [item.to_dict() for item in comparison.scenarios],
        "exposure_count": comparison.exposure_count,
        "mean_correctness_delta": comparison.mean_correctness_delta,
        "maximum_hard_failure_regression": comparison.maximum_hard_failure_regression,
        "latency_ratio": comparison.latency_ratio,
        "token_ratio": comparison.token_ratio,
    }


def _decision_payload(report: PromotionDecisionReport) -> dict[str, JSONValue]:
    return {
        "baseline_candidate_id": report.baseline_candidate_id,
        "tuned_candidate_id": report.tuned_candidate_id,
        "selected_prefix_id": report.selected_prefix_id,
        "policy": report.policy.to_dict(),
        "status": report.status.value,
        "termination_reason": report.termination_reason,
        "rollback_candidate_id": report.rollback_candidate_id,
        "holdout_exposure_count": report.holdout_exposure_count,
        "holdout_comparison": report.holdout_comparison.to_dict() if report.holdout_comparison is not None else None,
        "inference_evidence": report.inference_evidence.to_dict() if report.inference_evidence is not None else None,
        "target_improvement": report.target_improvement,
        "gates": [gate.to_dict() for gate in report.gates],
    }


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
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
