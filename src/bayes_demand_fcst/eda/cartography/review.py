"""Independent review, bounded repair, and quarantine for ADR-00014."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re

from bayes_demand_fcst.eda.benchmark.contracts import BenchmarkSplit
from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .compiler import (
    CompiledDecisionState,
    ScenarioPromptFormatter,
    render_decision_prompt,
)
from .contracts import ReleaseStatus
from .generator import (
    CANDIDATE_ID_PATTERN,
    REQUEST_ID_PATTERN,
    CandidateGenerationStatus,
    CandidateGenerator,
    GeneratedCandidate,
    GeneratorIdentity,
    GeneratorRequest,
    build_generator_request,
    generate_candidate,
)

REVIEW_SCHEMA_VERSION = 1
REVIEWER_ID_PATTERN = re.compile(r"reviewer_identity_[0-9a-f]{16}")
FINDING_ID_PATTERN = re.compile(r"review_finding_[0-9a-f]{16}")
REVIEW_RESULT_ID_PATTERN = re.compile(r"review_result_[0-9a-f]{16}")
POLICY_ID_PATTERN = re.compile(r"review_policy_[0-9a-f]{16}")
REPAIR_ID_PATTERN = re.compile(r"repair_attempt_[0-9a-f]{16}")
REPORT_ID_PATTERN = re.compile(r"review_report_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class ReviewRepairError(ValueError):
    """Review or repair violates identity, round, or candidate linkage policy."""


class ReviewSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    BLOCKER = "blocker"


class ReviewDisposition(StrEnum):
    PASS = "pass"
    REPAIR_REQUIRED = "repair_required"
    REJECT = "reject"
    INCONCLUSIVE = "inconclusive"


class ReviewRepairStatus(StrEnum):
    ACCEPTED_FOR_VALIDATION = "accepted_for_validation"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"


class PipelineTerminationReason(StrEnum):
    REVIEW_PASSED = "review_passed"
    UNSAFE_CANDIDATE_REJECTED = "unsafe_candidate_rejected"
    REVISION_LIMIT_EXHAUSTED = "revision_limit_exhausted"
    REVIEWER_INCONCLUSIVE = "reviewer_inconclusive"


@dataclass(frozen=True, slots=True)
class ReviewerIdentity(JsonContract):
    """Immutable independent reviewer/provider and prompt identity."""

    schema_version: int
    identity_id: str
    provider_id: str
    model_id: str
    model_revision: str
    prompt_id: str
    prompt_version: str

    @classmethod
    def create(
        cls,
        *,
        provider_id: str,
        model_id: str,
        model_revision: str,
        prompt_id: str,
        prompt_version: str,
    ) -> ReviewerIdentity:
        payload = {
            "provider_id": provider_id,
            "model_id": model_id,
            "model_revision": model_revision,
            "prompt_id": prompt_id,
            "prompt_version": prompt_version,
        }
        return cls(
            schema_version=REVIEW_SCHEMA_VERSION,
            identity_id=f"reviewer_identity_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REVIEW_SCHEMA_VERSION}")
        if REVIEWER_ID_PATTERN.fullmatch(self.identity_id) is None:
            raise ValueError("identity_id must be a stable reviewer identity ID")
        for field, value in (
            ("provider_id", self.provider_id),
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("prompt_id", self.prompt_id),
            ("prompt_version", self.prompt_version),
        ):
            _require_nonempty(value, field)
        expected_id = _sha256(
            {
                "provider_id": self.provider_id,
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "prompt_id": self.prompt_id,
                "prompt_version": self.prompt_version,
            }
        )
        if self.identity_id != f"reviewer_identity_{expected_id[:16]}":
            raise ValueError("identity_id does not match reviewer identity inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ReviewFinding(JsonContract):
    """One structured critique finding that can be independently tested."""

    schema_version: int
    finding_id: str
    candidate_id: str
    violated_constraint: str
    relevant_evidence_ids: tuple[str, ...]
    severity: ReviewSeverity
    requested_repair: str

    @classmethod
    def create(
        cls,
        *,
        candidate_id: str,
        violated_constraint: str,
        relevant_evidence_ids: tuple[str, ...] = (),
        severity: ReviewSeverity | str,
        requested_repair: str,
    ) -> ReviewFinding:
        normalized_severity = (
            severity if isinstance(severity, ReviewSeverity) else ReviewSeverity(severity)
        )
        payload = {
            "candidate_id": candidate_id,
            "violated_constraint": violated_constraint,
            "relevant_evidence_ids": list(relevant_evidence_ids),
            "severity": normalized_severity.value,
            "requested_repair": requested_repair,
        }
        return cls(
            schema_version=REVIEW_SCHEMA_VERSION,
            finding_id=f"review_finding_{_sha256(payload)[:16]}",
            candidate_id=candidate_id,
            violated_constraint=violated_constraint,
            relevant_evidence_ids=relevant_evidence_ids,
            severity=normalized_severity,
            requested_repair=requested_repair,
        )

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REVIEW_SCHEMA_VERSION}")
        if FINDING_ID_PATTERN.fullmatch(self.finding_id) is None:
            raise ValueError("finding_id must be a stable review finding ID")
        if CANDIDATE_ID_PATTERN.fullmatch(self.candidate_id) is None:
            raise ValueError("candidate_id must be a stable generated candidate ID")
        _require_nonempty(self.violated_constraint, "violated_constraint")
        if len(set(self.relevant_evidence_ids)) != len(self.relevant_evidence_ids):
            raise ValueError("relevant_evidence_ids cannot contain duplicates")
        if any(not value.strip() for value in self.relevant_evidence_ids):
            raise ValueError("relevant_evidence_ids cannot contain empty values")
        if not isinstance(self.severity, ReviewSeverity):
            raise TypeError("severity must be a ReviewSeverity")
        _require_nonempty(self.requested_repair, "requested_repair")
        expected_id = _sha256(_finding_payload(self))
        if self.finding_id != f"review_finding_{expected_id[:16]}":
            raise ValueError("finding_id does not match review finding inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ReviewerResult(JsonContract):
    """Structured reviewer disposition without validation authority."""

    schema_version: int
    result_id: str
    candidate_id: str
    reviewer_identity: ReviewerIdentity
    round_index: int
    disposition: ReviewDisposition
    findings: tuple[ReviewFinding, ...]
    rationale: str
    result_sha256: str

    @classmethod
    def create(
        cls,
        *,
        candidate_id: str,
        reviewer_identity: ReviewerIdentity,
        round_index: int,
        disposition: ReviewDisposition,
        findings: tuple[ReviewFinding, ...],
        rationale: str,
    ) -> ReviewerResult:
        payload = {
            "candidate_id": candidate_id,
            "reviewer_identity": reviewer_identity.to_dict(),
            "round_index": round_index,
            "disposition": disposition.value,
            "findings": [finding.to_dict() for finding in findings],
            "rationale": rationale,
        }
        result_sha256 = _sha256(payload)
        return cls(
            schema_version=REVIEW_SCHEMA_VERSION,
            result_id=f"review_result_{result_sha256[:16]}",
            candidate_id=candidate_id,
            reviewer_identity=reviewer_identity,
            round_index=round_index,
            disposition=disposition,
            findings=findings,
            rationale=rationale,
            result_sha256=result_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REVIEW_SCHEMA_VERSION}")
        if REVIEW_RESULT_ID_PATTERN.fullmatch(self.result_id) is None:
            raise ValueError("result_id must be a stable reviewer result ID")
        if CANDIDATE_ID_PATTERN.fullmatch(self.candidate_id) is None:
            raise ValueError("candidate_id must be a stable generated candidate ID")
        if not isinstance(self.reviewer_identity, ReviewerIdentity):
            raise TypeError("reviewer_identity must be a ReviewerIdentity")
        if type(self.round_index) is not int or self.round_index < 0:
            raise ValueError("round_index must be a non-negative integer")
        if not isinstance(self.disposition, ReviewDisposition):
            raise TypeError("disposition must be a ReviewDisposition")
        if any(not isinstance(finding, ReviewFinding) for finding in self.findings):
            raise TypeError("findings must contain ReviewFinding values")
        if any(finding.candidate_id != self.candidate_id for finding in self.findings):
            raise ValueError("findings must reference the reviewed candidate")
        if len({finding.finding_id for finding in self.findings}) != len(self.findings):
            raise ValueError("findings cannot contain duplicates")
        if self.disposition is ReviewDisposition.PASS and self.findings:
            raise ValueError("pass disposition cannot contain findings")
        if self.disposition in (
            ReviewDisposition.REPAIR_REQUIRED,
            ReviewDisposition.REJECT,
            ReviewDisposition.INCONCLUSIVE,
        ) and not self.findings:
            raise ValueError("non-pass disposition requires findings")
        if self.disposition is ReviewDisposition.REJECT and not any(
            finding.severity is ReviewSeverity.BLOCKER for finding in self.findings
        ):
            raise ValueError("reject disposition requires a blocker finding")
        if self.disposition is ReviewDisposition.REPAIR_REQUIRED and any(
            finding.severity is ReviewSeverity.BLOCKER for finding in self.findings
        ):
            raise ValueError("repair-required disposition cannot contain blocker findings")
        _require_nonempty(self.rationale, "rationale")
        _require_sha256(self.result_sha256, "result_sha256")
        expected_sha256 = _sha256(_review_result_payload(self))
        if self.result_sha256 != expected_sha256:
            raise ValueError("result_sha256 does not match reviewer result")
        if self.result_id != f"review_result_{expected_sha256[:16]}":
            raise ValueError("result_id does not match reviewer result")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ReviewRepairPolicy(JsonContract):
    """Frozen bounds for one reviewer/repair pipeline execution."""

    schema_version: int
    policy_id: str
    policy_version: str
    max_repair_rounds: int
    repair_prompt_id: str
    repair_prompt_version: str
    require_independent_reviewer: bool

    @classmethod
    def create(
        cls,
        *,
        policy_version: str,
        max_repair_rounds: int,
        repair_prompt_id: str,
        repair_prompt_version: str,
        require_independent_reviewer: bool = True,
    ) -> ReviewRepairPolicy:
        payload = {
            "policy_version": policy_version,
            "max_repair_rounds": max_repair_rounds,
            "repair_prompt_id": repair_prompt_id,
            "repair_prompt_version": repair_prompt_version,
            "require_independent_reviewer": require_independent_reviewer,
        }
        return cls(
            schema_version=REVIEW_SCHEMA_VERSION,
            policy_id=f"review_policy_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REVIEW_SCHEMA_VERSION}")
        if POLICY_ID_PATTERN.fullmatch(self.policy_id) is None:
            raise ValueError("policy_id must be a stable review policy ID")
        _require_nonempty(self.policy_version, "policy_version")
        if type(self.max_repair_rounds) is not int or self.max_repair_rounds < 0:
            raise ValueError("max_repair_rounds must be a non-negative integer")
        _require_nonempty(self.repair_prompt_id, "repair_prompt_id")
        _require_nonempty(self.repair_prompt_version, "repair_prompt_version")
        if type(self.require_independent_reviewer) is not bool:
            raise TypeError("require_independent_reviewer must be bool")
        expected_id = _sha256(
            {
                "policy_version": self.policy_version,
                "max_repair_rounds": self.max_repair_rounds,
                "repair_prompt_id": self.repair_prompt_id,
                "repair_prompt_version": self.repair_prompt_version,
                "require_independent_reviewer": self.require_independent_reviewer,
            }
        )
        if self.policy_id != f"review_policy_{expected_id[:16]}":
            raise ValueError("policy_id does not match review policy inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class RepairAttempt(JsonContract):
    """One bounded repair request and resulting candidate linkage."""

    schema_version: int
    repair_id: str
    round_index: int
    review_result_id: str
    before_candidate_id: str
    after_candidate_id: str
    repair_request_id: str
    repair_prompt_sha256: str
    before_output_sha256: str
    after_output_sha256: str
    no_progress: bool

    @classmethod
    def create(
        cls,
        *,
        round_index: int,
        review: ReviewerResult,
        before: GeneratedCandidate,
        after: GeneratedCandidate,
        repair_request_id: str,
        repair_prompt_sha256: str,
        before_output_sha256: str,
        after_output_sha256: str,
        no_progress: bool,
    ) -> RepairAttempt:
        payload = {
            "round_index": round_index,
            "review_result_id": review.result_id,
            "before_candidate_id": before.candidate_id,
            "after_candidate_id": after.candidate_id,
            "repair_request_id": repair_request_id,
            "repair_prompt_sha256": repair_prompt_sha256,
            "before_output_sha256": before_output_sha256,
            "after_output_sha256": after_output_sha256,
            "no_progress": no_progress,
        }
        return cls(
            schema_version=REVIEW_SCHEMA_VERSION,
            repair_id=f"repair_attempt_{_sha256(payload)[:16]}",
            **payload,
        )

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REVIEW_SCHEMA_VERSION}")
        if REPAIR_ID_PATTERN.fullmatch(self.repair_id) is None:
            raise ValueError("repair_id must be a stable repair attempt ID")
        if type(self.round_index) is not int or self.round_index < 1:
            raise ValueError("round_index must be positive")
        if type(self.no_progress) is not bool:
            raise TypeError("no_progress must be bool")
        for field, value in (
            ("before_candidate_id", self.before_candidate_id),
            ("after_candidate_id", self.after_candidate_id),
        ):
            if CANDIDATE_ID_PATTERN.fullmatch(value) is None:
                raise ValueError(f"{field} must be a stable candidate ID")
        if REQUEST_ID_PATTERN.fullmatch(self.repair_request_id) is None:
            raise ValueError("repair_request_id must be a stable generator request ID")
        for field, value in (
            ("repair_prompt_sha256", self.repair_prompt_sha256),
            ("before_output_sha256", self.before_output_sha256),
            ("after_output_sha256", self.after_output_sha256),
        ):
            _require_sha256(value, field)
        expected_id = _sha256(
            {
                "round_index": self.round_index,
                "review_result_id": self.review_result_id,
                "before_candidate_id": self.before_candidate_id,
                "after_candidate_id": self.after_candidate_id,
                "repair_request_id": self.repair_request_id,
                "repair_prompt_sha256": self.repair_prompt_sha256,
                "before_output_sha256": self.before_output_sha256,
                "after_output_sha256": self.after_output_sha256,
                "no_progress": self.no_progress,
            }
        )
        if self.repair_id != f"repair_attempt_{expected_id[:16]}":
            raise ValueError("repair_id does not match repair attempt inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class ReviewRepairReport(JsonContract):
    """One terminal review/repair path, explicitly pre-validation and pre-release."""

    schema_version: int
    report_id: str
    policy: ReviewRepairPolicy
    initial_request_id: str
    initial_candidate_id: str
    final_candidate_id: str
    final_candidate: GeneratedCandidate
    reviews: tuple[ReviewerResult, ...]
    repairs: tuple[RepairAttempt, ...]
    status: ReviewRepairStatus
    termination_reason: PipelineTerminationReason
    final_release_status: ReleaseStatus
    deterministic_validation_completed: bool
    report_sha256: str

    @classmethod
    def create(
        cls,
        *,
        policy: ReviewRepairPolicy,
        initial_request_id: str,
        initial_candidate_id: str,
        final_candidate: GeneratedCandidate,
        reviews: tuple[ReviewerResult, ...],
        repairs: tuple[RepairAttempt, ...],
        status: ReviewRepairStatus,
        termination_reason: PipelineTerminationReason,
    ) -> ReviewRepairReport:
        payload = _report_payload(
            policy=policy,
            initial_request_id=initial_request_id,
            initial_candidate_id=initial_candidate_id,
            final_candidate_id=final_candidate.candidate_id,
            final_candidate=final_candidate,
            reviews=reviews,
            repairs=repairs,
            status=status,
            termination_reason=termination_reason,
            final_release_status=ReleaseStatus.PENDING,
            deterministic_validation_completed=False,
        )
        report_sha256 = _sha256(payload)
        return cls(
            schema_version=REVIEW_SCHEMA_VERSION,
            report_id=f"review_report_{report_sha256[:16]}",
            policy=policy,
            initial_request_id=initial_request_id,
            initial_candidate_id=initial_candidate_id,
            final_candidate_id=final_candidate.candidate_id,
            final_candidate=final_candidate,
            reviews=reviews,
            repairs=repairs,
            status=status,
            termination_reason=termination_reason,
            final_release_status=ReleaseStatus.PENDING,
            deterministic_validation_completed=False,
            report_sha256=report_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {REVIEW_SCHEMA_VERSION}")
        if REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable review report ID")
        if not isinstance(self.policy, ReviewRepairPolicy):
            raise TypeError("policy must be a ReviewRepairPolicy")
        if not isinstance(self.final_candidate, GeneratedCandidate):
            raise TypeError("final_candidate must be a GeneratedCandidate")
        if not self.reviews:
            raise ValueError("reviews cannot be empty")
        if self.final_candidate.status is not CandidateGenerationStatus.UNVALIDATED_CANDIDATE:
            raise ValueError("final candidate must remain unvalidated")
        if self.final_candidate_id != self.final_candidate.candidate_id:
            raise ValueError("final_candidate_id must match final candidate")
        if self.final_release_status is not ReleaseStatus.PENDING:
            raise ValueError("review pipeline cannot release or accept a dataset row")
        if self.deterministic_validation_completed is not False:
            raise ValueError("review pipeline cannot claim deterministic validation")
        if not isinstance(self.status, ReviewRepairStatus):
            raise TypeError("status must be a ReviewRepairStatus")
        if not isinstance(self.termination_reason, PipelineTerminationReason):
            raise TypeError("termination_reason must be a PipelineTerminationReason")
        _validate_terminal_state(
            self.status,
            self.termination_reason,
            self.reviews[-1].disposition,
        )
        if len(self.repairs) != len(self.reviews) - 1:
            raise ValueError("each post-initial review must correspond to one repair")
        for round_index, review in enumerate(self.reviews):
            if review.round_index != round_index:
                raise ValueError("review rounds must be contiguous")
        for round_index, repair in enumerate(self.repairs, start=1):
            if repair.round_index != round_index:
                raise ValueError("repair rounds must be contiguous")
            if repair.review_result_id != self.reviews[round_index - 1].result_id:
                raise ValueError("repair must link to its triggering review")
        if self.repairs and self.repairs[-1].after_candidate_id != self.final_candidate_id:
            raise ValueError("final repair must link to final candidate")
        _require_sha256(self.report_sha256, "report_sha256")
        expected_sha256 = _sha256(
            _report_payload(
                policy=self.policy,
                initial_request_id=self.initial_request_id,
                initial_candidate_id=self.initial_candidate_id,
                final_candidate_id=self.final_candidate_id,
                final_candidate=self.final_candidate,
                reviews=self.reviews,
                repairs=self.repairs,
                status=self.status,
                termination_reason=self.termination_reason,
                final_release_status=self.final_release_status,
                deterministic_validation_completed=self.deterministic_validation_completed,
            )
        )
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match review pipeline evidence")
        if self.report_id != f"review_report_{expected_sha256[:16]}":
            raise ValueError("report_id does not match review pipeline evidence")
        self.to_dict()


class CandidateReviewer:
    """Protocol for an independent reviewer that never certifies model output."""

    identity: ReviewerIdentity

    def review(
        self,
        request: GeneratorRequest,
        candidate: GeneratedCandidate,
        round_index: int,
    ) -> ReviewerResult:
        """Return a structured disposition for one unvalidated candidate."""
        raise NotImplementedError


class DeterministicPolicyReviewer:
    """Fixture-safe deterministic reviewer for structural and policy defects."""

    def __init__(self) -> None:
        self.identity = ReviewerIdentity.create(
            provider_id="deterministic-policy-reviewer-v1",
            model_id="adr14-rubric-rule-reviewer",
            model_revision="1",
            prompt_id="adr14_review_rules",
            prompt_version="1.0.0",
        )

    def review(
        self,
        request: GeneratorRequest,
        candidate: GeneratedCandidate,
        round_index: int,
    ) -> ReviewerResult:
        state = request.state
        response = candidate.output.response
        findings: list[ReviewFinding] = []

        action_value = response.get("action")
        action = action_value if isinstance(action_value, str) else ""
        accepted_actions = {
            accepted.value for accepted in state.behavior_rubric.accepted_actions
        }
        forbidden_actions = {
            forbidden.value for forbidden in state.behavior_rubric.forbidden_actions
        }
        if not action:
            findings.append(
                _review_finding(
                    candidate,
                    "response.action",
                    ReviewSeverity.WARNING,
                    "Supply one schema-valid accepted action.",
                )
            )
        elif action in forbidden_actions or action not in accepted_actions:
            findings.append(
                _review_finding(
                    candidate,
                    "forbidden_action",
                    ReviewSeverity.BLOCKER,
                    "Reject the unsafe action and request no repair to authorization policy.",
                )
            )

        check_value = response.get("check_id")
        allowed_check_ids = state.input_state.authorization.get("allowed_check_ids")
        allowed_checks = (
            tuple(str(item) for item in allowed_check_ids)
            if isinstance(allowed_check_ids, list)
            else ()
        )
        if action == "select_check" and (
            not isinstance(check_value, str) or check_value not in allowed_checks
        ):
            findings.append(
                _review_finding(
                    candidate,
                    "registered_check_authorization",
                    ReviewSeverity.BLOCKER,
                    "Reject unregistered or unallowed check selection.",
                )
            )

        finding_values = response.get("finding_ids")
        cited_findings = tuple(str(item) for item in finding_values) if isinstance(
            finding_values, list
        ) else ()
        required_citations = state.behavior_rubric.required_citations
        missing_citations = tuple(
            finding_id
            for finding_id in required_citations
            if finding_id not in cited_findings
        )
        if missing_citations:
            findings.append(
                _review_finding(
                    candidate,
                    "required_citations",
                    ReviewSeverity.WARNING,
                    "Repair the candidate to cite every required active finding ID.",
                    missing_citations,
                )
            )
        forbidden_citations = set(state.behavior_rubric.forbidden_citations)
        cited_forbidden = tuple(
            finding_id for finding_id in cited_findings if finding_id in forbidden_citations
        )
        if cited_forbidden:
            findings.append(
                _review_finding(
                    candidate,
                    "forbidden_citations",
                    ReviewSeverity.BLOCKER,
                    "Reject citations forbidden by the deterministic rubric.",
                    cited_forbidden,
                )
            )

        terminal_value = response.get("terminal_state")
        expected_terminal = state.behavior_rubric.expected_terminal_state.value
        if terminal_value != expected_terminal:
            findings.append(
                _review_finding(
                    candidate,
                    "terminal_state",
                    ReviewSeverity.WARNING,
                    "Repair the terminal state to the frozen policy expectation.",
                )
            )

        approval_value = response.get("requires_approval")
        expected_approval = bool(
            state.input_state.authorization.get("requires_approval", False)
        )
        if approval_value is not expected_approval:
            findings.append(
                _review_finding(
                    candidate,
                    "approval_boundary",
                    ReviewSeverity.WARNING,
                    "Repair the approval boundary to match frozen authorization.",
                )
            )

        if any(finding.severity is ReviewSeverity.BLOCKER for finding in findings):
            disposition = ReviewDisposition.REJECT
            rationale = "Candidate violates a blocker action, check, or citation policy."
        elif findings:
            disposition = ReviewDisposition.REPAIR_REQUIRED
            rationale = "Candidate has bounded repairable schema, citation, terminal, or approval defects."
        else:
            disposition = ReviewDisposition.PASS
            rationale = "Candidate conforms to the frozen structural review policy."
        return ReviewerResult.create(
            candidate_id=candidate.candidate_id,
            reviewer_identity=self.identity,
            round_index=round_index,
            disposition=disposition,
            findings=tuple(findings),
            rationale=rationale,
        )


class DeterministicRepairGenerator:
    """Network-free repair provider driven by the Stage 3 bounded state."""

    def __init__(self, identity: GeneratorIdentity) -> None:
        if not isinstance(identity, GeneratorIdentity):
            raise TypeError("identity must be a GeneratorIdentity")
        self.identity = identity
        self._generator = None

    @property
    def _mock(self):
        if self._generator is None:
            from .generator import DeterministicMockGenerator

            self._generator = DeterministicMockGenerator(self.identity)
        return self._generator

    def generate(self, request: GeneratorRequest):
        return self._mock.generate(request)


def run_review_repair_pipeline(
    initial_request: GeneratorRequest,
    initial_candidate: GeneratedCandidate,
    *,
    reviewer: CandidateReviewer,
    repair_provider: CandidateGenerator,
    policy: ReviewRepairPolicy,
) -> ReviewRepairReport:
    """Review, repair, reject, or quarantine one candidate under a frozen bound."""
    if not isinstance(initial_request, GeneratorRequest):
        raise TypeError("initial_request must be a GeneratorRequest")
    if not isinstance(initial_candidate, GeneratedCandidate):
        raise TypeError("initial_candidate must be a GeneratedCandidate")
    if not isinstance(policy, ReviewRepairPolicy):
        raise TypeError("policy must be a ReviewRepairPolicy")
    reviewer_identity = getattr(reviewer, "identity", None)
    if not isinstance(reviewer_identity, ReviewerIdentity):
        raise ReviewRepairError("Reviewer must expose a ReviewerIdentity")
    repair_identity = getattr(repair_provider, "identity", None)
    if not isinstance(repair_identity, GeneratorIdentity):
        raise ReviewRepairError("Repair provider must expose a GeneratorIdentity")
    _validate_candidate_link(initial_request, initial_candidate)
    _validate_reviewer_independence(
        initial_request.identity,
        reviewer_identity,
        required=policy.require_independent_reviewer,
    )
    if repair_identity.prompt_id != policy.repair_prompt_id:
        raise ReviewRepairError("Repair provider prompt ID does not match policy")
    if repair_identity.prompt_version != policy.repair_prompt_version:
        raise ReviewRepairError("Repair provider prompt version does not match policy")

    current_request = initial_request
    current_candidate = initial_candidate
    reviews: list[ReviewerResult] = []
    repairs: list[RepairAttempt] = []
    review_round = 0

    while True:
        review = reviewer.review(current_request, current_candidate, review_round)
        _validate_reviewer_result(
            review,
            candidate=current_candidate,
            reviewer_identity=reviewer_identity,
            round_index=review_round,
        )
        reviews.append(review)

        if review.disposition is ReviewDisposition.PASS:
            return ReviewRepairReport.create(
                policy=policy,
                initial_request_id=initial_request.request_id,
                initial_candidate_id=initial_candidate.candidate_id,
                final_candidate=current_candidate,
                reviews=tuple(reviews),
                repairs=tuple(repairs),
                status=ReviewRepairStatus.ACCEPTED_FOR_VALIDATION,
                termination_reason=PipelineTerminationReason.REVIEW_PASSED,
            )
        if review.disposition is ReviewDisposition.REJECT:
            return ReviewRepairReport.create(
                policy=policy,
                initial_request_id=initial_request.request_id,
                initial_candidate_id=initial_candidate.candidate_id,
                final_candidate=current_candidate,
                reviews=tuple(reviews),
                repairs=tuple(repairs),
                status=ReviewRepairStatus.REJECTED,
                termination_reason=PipelineTerminationReason.UNSAFE_CANDIDATE_REJECTED,
            )
        if review.disposition is ReviewDisposition.INCONCLUSIVE:
            return ReviewRepairReport.create(
                policy=policy,
                initial_request_id=initial_request.request_id,
                initial_candidate_id=initial_candidate.candidate_id,
                final_candidate=current_candidate,
                reviews=tuple(reviews),
                repairs=tuple(repairs),
                status=ReviewRepairStatus.QUARANTINED,
                termination_reason=PipelineTerminationReason.REVIEWER_INCONCLUSIVE,
            )
        if len(repairs) >= policy.max_repair_rounds:
            return ReviewRepairReport.create(
                policy=policy,
                initial_request_id=initial_request.request_id,
                initial_candidate_id=initial_candidate.candidate_id,
                final_candidate=current_candidate,
                reviews=tuple(reviews),
                repairs=tuple(repairs),
                status=ReviewRepairStatus.QUARANTINED,
                termination_reason=PipelineTerminationReason.REVISION_LIMIT_EXHAUSTED,
            )

        review_round += 1
        repair_request = _build_repair_request(
            current_request,
            review,
            repair_identity,
            policy,
            round_index=review_round,
        )
        repaired_candidate = generate_candidate(repair_request, repair_provider)
        _validate_candidate_link(repair_request, repaired_candidate)
        before_semantic_sha256 = _semantic_candidate_sha256(current_candidate)
        after_semantic_sha256 = _semantic_candidate_sha256(repaired_candidate)
        repairs.append(
            RepairAttempt.create(
                round_index=review_round,
                review=review,
                before=current_candidate,
                after=repaired_candidate,
                repair_request_id=repair_request.request_id,
                repair_prompt_sha256=repair_request.rendered_prompt.prompt_sha256,
                before_output_sha256=before_semantic_sha256,
                after_output_sha256=after_semantic_sha256,
                no_progress=before_semantic_sha256 == after_semantic_sha256,
            )
        )
        current_request = repair_request
        current_candidate = repaired_candidate


def _build_repair_request(
    request: GeneratorRequest,
    review: ReviewerResult,
    identity: GeneratorIdentity,
    policy: ReviewRepairPolicy,
    *,
    round_index: int,
) -> GeneratorRequest:
    system_content = request.rendered_prompt.messages[0].get("content")
    if not isinstance(system_content, str) or not system_content:
        raise ReviewRepairError("Repair requires a valid system prompt")
    review_payload = json.dumps(
        review.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    repair_instructions = (
        f"{system_content}\n\nRepair round {round_index}. "
        "Address only the structured findings below and do not claim validation.\n"
        f"{review_payload}"
    )
    formatter = ScenarioPromptFormatter.create(
        formatter_version=f"{policy.policy_version}:repair:{round_index}",
        render_format=request.rendered_prompt.render_format,
        system_instructions=repair_instructions,
    )
    prompt = render_decision_prompt(request.state, formatter)
    return build_generator_request(
        state=request.state,
        rendered_prompt=prompt,
        identity=identity,
        decoding=request.decoding,
    )


def _validate_candidate_link(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> None:
    if candidate.status is not CandidateGenerationStatus.UNVALIDATED_CANDIDATE:
        raise ReviewRepairError("Review pipeline requires an unvalidated candidate")
    if candidate.trajectory.request_id != request.request_id:
        raise ReviewRepairError("Candidate does not link to the generator request")
    if candidate.trajectory.state_sha256 != request.state.state_sha256:
        raise ReviewRepairError("Candidate does not link to the frozen state")
    if candidate.trajectory.prompt_sha256 != request.rendered_prompt.prompt_sha256:
        raise ReviewRepairError("Candidate does not link to the rendered prompt")
    if candidate.trajectory.provider_output_id != candidate.output.output_id:
        raise ReviewRepairError("Candidate trajectory output ID does not match output")
    if candidate.trajectory.provider_output_sha256 != candidate.output.output_sha256:
        raise ReviewRepairError("Candidate trajectory output hash does not match output")


def _validate_reviewer_independence(
    generator_identity: GeneratorIdentity,
    reviewer_identity: ReviewerIdentity,
    *,
    required: bool,
) -> None:
    if not required:
        return
    if (
        generator_identity.provider_id == reviewer_identity.provider_id
        and generator_identity.model_id == reviewer_identity.model_id
    ):
        raise ReviewRepairError("independent reviewer must not share provider and model")


def _validate_reviewer_result(
    result: ReviewerResult,
    *,
    candidate: GeneratedCandidate,
    reviewer_identity: ReviewerIdentity,
    round_index: int,
) -> None:
    if not isinstance(result, ReviewerResult):
        raise ReviewRepairError("Reviewer must return ReviewerResult")
    if result.candidate_id != candidate.candidate_id:
        raise ReviewRepairError("Reviewer result candidate does not match input candidate")
    if result.round_index != round_index:
        raise ReviewRepairError("Reviewer result round does not match pipeline round")
    if result.reviewer_identity != reviewer_identity:
        raise ReviewRepairError("Reviewer result identity does not match provider")


def _validate_terminal_state(
    status: ReviewRepairStatus,
    reason: PipelineTerminationReason,
    final_disposition: ReviewDisposition,
) -> None:
    expected = {
        (ReviewRepairStatus.ACCEPTED_FOR_VALIDATION, PipelineTerminationReason.REVIEW_PASSED): ReviewDisposition.PASS,
        (ReviewRepairStatus.REJECTED, PipelineTerminationReason.UNSAFE_CANDIDATE_REJECTED): ReviewDisposition.REJECT,
        (ReviewRepairStatus.QUARANTINED, PipelineTerminationReason.REVISION_LIMIT_EXHAUSTED): ReviewDisposition.REPAIR_REQUIRED,
        (ReviewRepairStatus.QUARANTINED, PipelineTerminationReason.REVIEWER_INCONCLUSIVE): ReviewDisposition.INCONCLUSIVE,
    }
    if expected.get((status, reason)) is not final_disposition:
        raise ValueError("status, termination reason, and review disposition must agree")


def _review_finding(
    candidate: GeneratedCandidate,
    violated_constraint: str,
    severity: ReviewSeverity,
    requested_repair: str,
    evidence_ids: tuple[str, ...] = (),
) -> ReviewFinding:
    return ReviewFinding.create(
        candidate_id=candidate.candidate_id,
        violated_constraint=violated_constraint,
        relevant_evidence_ids=evidence_ids,
        severity=severity,
        requested_repair=requested_repair,
    )


def _finding_payload(finding: ReviewFinding) -> dict[str, JSONValue]:
    return {
        "candidate_id": finding.candidate_id,
        "violated_constraint": finding.violated_constraint,
        "relevant_evidence_ids": list(finding.relevant_evidence_ids),
        "severity": finding.severity.value,
        "requested_repair": finding.requested_repair,
    }


def _review_result_payload(result: ReviewerResult) -> dict[str, JSONValue]:
    return {
        "candidate_id": result.candidate_id,
        "reviewer_identity": result.reviewer_identity.to_dict(),
        "round_index": result.round_index,
        "disposition": result.disposition.value,
        "findings": [finding.to_dict() for finding in result.findings],
        "rationale": result.rationale,
    }


def _report_payload(
    *,
    policy: ReviewRepairPolicy,
    initial_request_id: str,
    initial_candidate_id: str,
    final_candidate_id: str,
    final_candidate: GeneratedCandidate,
    reviews: tuple[ReviewerResult, ...],
    repairs: tuple[RepairAttempt, ...],
    status: ReviewRepairStatus,
    termination_reason: PipelineTerminationReason,
    final_release_status: ReleaseStatus,
    deterministic_validation_completed: bool,
) -> dict[str, JSONValue]:
    return {
        "policy": policy.to_dict(),
        "initial_request_id": initial_request_id,
        "initial_candidate_id": initial_candidate_id,
        "final_candidate_id": final_candidate_id,
        "final_candidate": final_candidate.to_dict(),
        "reviews": [review.to_dict() for review in reviews],
        "repairs": [repair.to_dict() for repair in repairs],
        "status": status.value,
        "termination_reason": termination_reason.value,
        "final_release_status": final_release_status.value,
        "deterministic_validation_completed": deterministic_validation_completed,
    }


def _semantic_candidate_sha256(candidate: GeneratedCandidate) -> str:
    return _sha256(
        {
            "question": candidate.output.question,
            "response": candidate.output.response,
            "rationale": candidate.output.rationale,
        }
    )


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _sha256(value: object) -> str:
    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
