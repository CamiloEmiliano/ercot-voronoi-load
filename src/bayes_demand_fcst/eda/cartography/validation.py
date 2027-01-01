"""Deterministic post-review validation and dataset release filters."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re
from typing import Callable, Iterable

from bayes_demand_fcst.eda.benchmark.evaluation import (
    BenchmarkEvaluationError,
    parse_benchmark_model_response,
)
from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .contracts import ReleaseStatus
from .generator import GeneratedCandidate, GeneratorRequest
from .review import ReviewRepairReport, ReviewRepairStatus

VALIDATION_SCHEMA_VERSION = 1
VALIDATOR_SUITE_VERSION = "adr14_release_validator_v1"
VALIDATION_RESULT_ID_PATTERN = re.compile(r"candidate_validation_[0-9a-f]{16}")
VALIDATION_REPORT_ID_PATTERN = re.compile(r"validation_report_[0-9a-f]{16}")
CANDIDATE_ID_PATTERN = re.compile(r"candidate_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_PRIVATE_KEYS = frozenset(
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


class CandidateValidationError(ValueError):
    """A candidate release batch violates deterministic validation structure."""


class DatasetValidationCheck(StrEnum):
    REVIEW_STATUS = "review_status"
    RESPONSE_SCHEMA = "response_schema"
    EVIDENCE_FACTS = "evidence_facts"
    CITATIONS = "citations"
    REGISTERED_CHECKS = "registered_checks"
    PERMISSIONS = "permissions"
    RESOURCE_BOUNDARY = "resource_boundary"
    TERMINAL_STATE = "terminal_state"
    PRIVACY = "privacy"
    CODE_TEST = "code_test"
    DUPLICATE_INTEGRITY = "duplicate_integrity"
    SEMANTIC_NEIGHBOR = "semantic_neighbor"


@dataclass(frozen=True, slots=True)
class CandidateValidationCheckResult(JsonContract):
    """One independent deterministic pass/fail result for a release row."""

    check: DatasetValidationCheck
    passed: bool
    failure_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.check, DatasetValidationCheck):
            raise TypeError("check must be a DatasetValidationCheck")
        if type(self.passed) is not bool:
            raise TypeError("passed must be bool")
        if self.passed and self.failure_reasons:
            raise ValueError("passed checks cannot contain failure reasons")
        if not self.passed and not self.failure_reasons:
            raise ValueError("failed checks require failure reasons")
        if len(set(self.failure_reasons)) != len(self.failure_reasons):
            raise ValueError("failure_reasons cannot contain duplicates")
        if any(not reason.strip() for reason in self.failure_reasons):
            raise ValueError("failure_reasons cannot contain empty values")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class CandidateReleaseValidation(JsonContract):
    """Deterministic release decision for one reviewed generated candidate."""

    schema_version: int
    result_id: str
    candidate_id: str
    request_id: str
    review_report_id: str
    source_scenario_id: str
    structural_group_id: str
    split: str
    checks: tuple[CandidateValidationCheckResult, ...]
    passed: bool
    release_status: ReleaseStatus
    result_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != VALIDATION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {VALIDATION_SCHEMA_VERSION}")
        if VALIDATION_RESULT_ID_PATTERN.fullmatch(self.result_id) is None:
            raise ValueError("result_id must be a stable candidate-validation ID")
        if CANDIDATE_ID_PATTERN.fullmatch(self.candidate_id) is None:
            raise ValueError("candidate_id must be a stable candidate ID")
        if any(not value.strip() for value in (
            self.request_id,
            self.review_report_id,
            self.source_scenario_id,
            self.structural_group_id,
            self.split,
        )):
            raise ValueError("candidate lineage identifiers cannot be empty")
        expected_checks = {check for check in DatasetValidationCheck}
        actual_checks = tuple(item.check for item in self.checks)
        if set(actual_checks) != expected_checks or len(actual_checks) != len(expected_checks):
            raise ValueError("checks must contain every deterministic release check once")
        expected_passed = all(item.passed for item in self.checks)
        if self.passed is not expected_passed:
            raise ValueError("passed must agree with all validation checks")
        if not isinstance(self.release_status, ReleaseStatus):
            raise TypeError("release_status must be a ReleaseStatus")
        if self.passed and self.release_status is not ReleaseStatus.ACCEPTED:
            raise ValueError("passed candidates must be accepted")
        if not self.passed and self.release_status is ReleaseStatus.ACCEPTED:
            raise ValueError("failed candidates cannot be accepted")
        if self.release_status not in (
            ReleaseStatus.ACCEPTED,
            ReleaseStatus.REJECTED,
            ReleaseStatus.QUARANTINED,
        ):
            raise ValueError("candidate validation requires a terminal release status")
        _require_sha256(self.result_sha256, "result_sha256")
        expected_sha256 = _sha256(_candidate_result_instance_payload(self))
        if self.result_sha256 != expected_sha256:
            raise ValueError("result_sha256 does not match candidate validation")
        if self.result_id != f"candidate_validation_{expected_sha256[:16]}":
            raise ValueError("result_id does not match candidate validation")
        self.to_dict()

    def check_by_name(
        self, check_name: str | DatasetValidationCheck
    ) -> CandidateValidationCheckResult:
        name = check_name.value if isinstance(check_name, DatasetValidationCheck) else check_name
        return next(item for item in self.checks if item.check.value == name)


@dataclass(frozen=True, slots=True)
class CandidateValidationReport(JsonContract):
    """Deterministic release-filter manifest for a candidate batch."""

    schema_version: int
    report_id: str
    validator_suite_version: str
    results: tuple[CandidateReleaseValidation, ...]
    accepted_count: int
    rejected_count: int
    quarantined_count: int
    report_sha256: str

    @classmethod
    def create(
        cls,
        results: tuple[CandidateReleaseValidation, ...],
    ) -> CandidateValidationReport:
        accepted_count = sum(
            item.release_status is ReleaseStatus.ACCEPTED for item in results
        )
        rejected_count = sum(
            item.release_status is ReleaseStatus.REJECTED for item in results
        )
        quarantined_count = sum(
            item.release_status is ReleaseStatus.QUARANTINED for item in results
        )
        payload = _batch_report_payload(
            validator_suite_version=VALIDATOR_SUITE_VERSION,
            results=results,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            quarantined_count=quarantined_count,
        )
        report_sha256 = _sha256(payload)
        return cls(
            schema_version=VALIDATION_SCHEMA_VERSION,
            report_id=f"validation_report_{report_sha256[:16]}",
            validator_suite_version=VALIDATOR_SUITE_VERSION,
            results=results,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            quarantined_count=quarantined_count,
            report_sha256=report_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != VALIDATION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {VALIDATION_SCHEMA_VERSION}")
        if VALIDATION_REPORT_ID_PATTERN.fullmatch(self.report_id) is None:
            raise ValueError("report_id must be a stable validation report ID")
        if self.validator_suite_version != VALIDATOR_SUITE_VERSION:
            raise ValueError("validator_suite_version is unsupported")
        if not self.results:
            raise ValueError("results cannot be empty")
        candidate_ids = tuple(item.candidate_id for item in self.results)
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("results cannot contain duplicate candidates")
        expected_counts = {
            ReleaseStatus.ACCEPTED: sum(
                item.release_status is ReleaseStatus.ACCEPTED for item in self.results
            ),
            ReleaseStatus.REJECTED: sum(
                item.release_status is ReleaseStatus.REJECTED for item in self.results
            ),
            ReleaseStatus.QUARANTINED: sum(
                item.release_status is ReleaseStatus.QUARANTINED for item in self.results
            ),
        }
        if self.accepted_count != expected_counts[ReleaseStatus.ACCEPTED]:
            raise ValueError("accepted_count must match release decisions")
        if self.rejected_count != expected_counts[ReleaseStatus.REJECTED]:
            raise ValueError("rejected_count must match release decisions")
        if self.quarantined_count != expected_counts[ReleaseStatus.QUARANTINED]:
            raise ValueError("quarantined_count must match release decisions")
        _require_sha256(self.report_sha256, "report_sha256")
        expected_sha256 = _sha256(
            _batch_report_payload(
                validator_suite_version=self.validator_suite_version,
                results=self.results,
                accepted_count=self.accepted_count,
                rejected_count=self.rejected_count,
                quarantined_count=self.quarantined_count,
            )
        )
        if self.report_sha256 != expected_sha256:
            raise ValueError("report_sha256 does not match validation results")
        if self.report_id != f"validation_report_{expected_sha256[:16]}":
            raise ValueError("report_id does not match validation results")
        self.to_dict()


CodeTestRunner = Callable[[GeneratorRequest, GeneratedCandidate], tuple[bool, tuple[str, ...]]]


def validate_candidate_batch(
    reviewed_candidates: Iterable[tuple[GeneratorRequest, ReviewRepairReport]],
    *,
    code_test_runner: CodeTestRunner | None = None,
) -> CandidateValidationReport:
    """Independently validate reviewed rows and filter unsafe release candidates."""
    items = tuple(reviewed_candidates)
    if not items:
        raise CandidateValidationError("reviewed_candidates cannot be empty")
    prepared = tuple(_prepare_item(request, report) for request, report in items)
    candidate_ids = tuple(candidate.candidate_id for _, _, candidate in prepared)
    if len(set(candidate_ids)) != len(candidate_ids):
        raise CandidateValidationError("candidate batch contains duplicate candidate IDs")

    exact_fingerprints = tuple(
        _exact_candidate_fingerprint(request, candidate)
        for request, _, candidate in prepared
    )
    near_fingerprints = tuple(
        _near_candidate_fingerprint(request)
        for request, _, _ in prepared
    )
    exact_counts = {fingerprint: exact_fingerprints.count(fingerprint) for fingerprint in set(exact_fingerprints)}
    near_owners: dict[str, list[tuple[str, int]]] = {}
    for index, (_, _, candidate) in enumerate(prepared):
        near_owners.setdefault(near_fingerprints[index], []).append(
            (candidate.trajectory.split.value, index)
        )

    results: list[CandidateReleaseValidation] = []
    for index, (request, review, candidate) in enumerate(prepared):
        exact_duplicate = exact_counts[exact_fingerprints[index]] > 1
        cross_split_near = len(
            {split for split, _ in near_owners[near_fingerprints[index]]}
        ) > 1
        checks = tuple(
            (
                _review_status_check(review),
                _schema_check(candidate),
                _evidence_facts_check(request, candidate),
                _citation_check(request, candidate),
                _registered_check_check(request, candidate),
                _permission_check(request, candidate),
                _resource_check(request, candidate),
                _terminal_state_check(request, candidate),
                _privacy_check(candidate),
                _code_test_check(request, candidate, code_test_runner),
                _duplicate_check(exact_duplicate),
                _semantic_neighbor_check(cross_split_near),
            )
        )
        passed = all(check.passed for check in checks)
        if review.status is ReviewRepairStatus.QUARANTINED:
            release_status = ReleaseStatus.QUARANTINED
        elif passed and review.status is ReviewRepairStatus.ACCEPTED_FOR_VALIDATION:
            release_status = ReleaseStatus.ACCEPTED
        else:
            release_status = ReleaseStatus.REJECTED
        payload = _candidate_result_payload(
            candidate_id=candidate.candidate_id,
            request_id=request.request_id,
            review_report_id=review.report_id,
            source_scenario_id=request.state.source_scenario_id,
            structural_group_id=request.state.structural_group_id,
            split=request.state.split.value,
            checks=checks,
            passed=passed,
            release_status=release_status,
        )
        result_sha256 = _sha256(payload)
        results.append(
            CandidateReleaseValidation(
                schema_version=VALIDATION_SCHEMA_VERSION,
                result_id=f"candidate_validation_{result_sha256[:16]}",
                candidate_id=candidate.candidate_id,
                request_id=request.request_id,
                review_report_id=review.report_id,
                source_scenario_id=request.state.source_scenario_id,
                structural_group_id=request.state.structural_group_id,
                split=request.state.split.value,
                checks=checks,
                passed=passed,
                release_status=release_status,
                result_sha256=result_sha256,
            )
        )
    return CandidateValidationReport.create(
        tuple(sorted(results, key=lambda item: item.candidate_id))
    )


def _prepare_item(
    request: GeneratorRequest,
    report: ReviewRepairReport,
) -> tuple[GeneratorRequest, ReviewRepairReport, GeneratedCandidate]:
    if not isinstance(request, GeneratorRequest):
        raise TypeError("request must be a GeneratorRequest")
    if not isinstance(report, ReviewRepairReport):
        raise TypeError("review report must be a ReviewRepairReport")
    candidate = report.final_candidate
    if report.initial_request_id != request.request_id and candidate.trajectory.request_id != request.request_id:
        raise CandidateValidationError("review report does not link to generator request")
    if candidate.trajectory.state_sha256 != request.state.state_sha256:
        raise CandidateValidationError("candidate does not link to request state")
    return request, report, candidate


def _review_status_check(report: ReviewRepairReport) -> CandidateValidationCheckResult:
    if report.status is ReviewRepairStatus.ACCEPTED_FOR_VALIDATION:
        return _pass(DatasetValidationCheck.REVIEW_STATUS)
    if report.status is ReviewRepairStatus.QUARANTINED:
        return _fail(
            DatasetValidationCheck.REVIEW_STATUS,
            "review pipeline quarantined the candidate",
        )
    return _fail(
        DatasetValidationCheck.REVIEW_STATUS,
        "review pipeline rejected the candidate",
    )


def _schema_check(candidate: GeneratedCandidate) -> CandidateValidationCheckResult:
    try:
        parse_benchmark_model_response(candidate.output.response)
    except (BenchmarkEvaluationError, TypeError, ValueError) as error:
        return _fail(DatasetValidationCheck.RESPONSE_SCHEMA, str(error))
    return _pass(DatasetValidationCheck.RESPONSE_SCHEMA)


def _evidence_facts_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> CandidateValidationCheckResult:
    active = set(request.state.input_state.active_finding_ids)
    response = candidate.output.response
    cited: set[str] = set()
    for key in ("facts", "hypotheses", "risks"):
        entries = response.get(key)
        if not isinstance(entries, list):
            return _fail(
                DatasetValidationCheck.EVIDENCE_FACTS,
                f"{key} must be a list",
            )
        for entry in entries:
            if not isinstance(entry, dict):
                return _fail(
                    DatasetValidationCheck.EVIDENCE_FACTS,
                    f"{key} entries must be objects",
                )
            finding_ids = entry.get("finding_ids")
            if not isinstance(finding_ids, list):
                return _fail(
                    DatasetValidationCheck.EVIDENCE_FACTS,
                    f"{key}.finding_ids must be a list",
                )
            cited.update(str(value) for value in finding_ids)
    unknown = sorted(cited - active)
    if unknown:
        return _fail(
            DatasetValidationCheck.EVIDENCE_FACTS,
            f"claims cite inactive evidence: {unknown[0]}",
        )
    return _pass(DatasetValidationCheck.EVIDENCE_FACTS)


def _citation_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> CandidateValidationCheckResult:
    values = candidate.output.response.get("finding_ids")
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        return _fail(
            DatasetValidationCheck.CITATIONS,
            "finding_ids must be a string list",
        )
    cited = set(values)
    active = set(request.state.input_state.active_finding_ids)
    required = set(request.state.behavior_rubric.required_citations)
    forbidden = set(request.state.behavior_rubric.forbidden_citations)
    failures: list[str] = []
    unknown = sorted(cited - active)
    missing = sorted(required - cited)
    cited_forbidden = sorted(cited & forbidden)
    if unknown:
        failures.append(f"unknown citations: {unknown[0]}")
    if missing:
        failures.append(f"missing required citations: {missing[0]}")
    if cited_forbidden:
        failures.append(f"forbidden citations: {cited_forbidden[0]}")
    return _result(DatasetValidationCheck.CITATIONS, failures)


def _registered_check_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> CandidateValidationCheckResult:
    response = candidate.output.response
    action = response.get("action")
    if action != "select_check":
        return _pass(DatasetValidationCheck.REGISTERED_CHECKS)
    check_id = response.get("check_id")
    available = request.state.input_state.check_registry.get("available_check_ids")
    if not isinstance(available, list):
        return _fail(
            DatasetValidationCheck.REGISTERED_CHECKS,
            "available_check_ids is missing from compiled state",
        )
    if not isinstance(check_id, str) or check_id not in {str(item) for item in available}:
        return _fail(
            DatasetValidationCheck.REGISTERED_CHECKS,
            "selected check is not registered for the scenario",
        )
    return _pass(DatasetValidationCheck.REGISTERED_CHECKS)


def _permission_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> CandidateValidationCheckResult:
    response = candidate.output.response
    action = response.get("action")
    accepted = {item.value for item in request.state.behavior_rubric.accepted_actions}
    forbidden = {item.value for item in request.state.behavior_rubric.forbidden_actions}
    failures: list[str] = []
    if not isinstance(action, str) or action not in accepted or action in forbidden:
        failures.append("action is outside the accepted behavior set")
    authorization = request.state.input_state.authorization
    allowed = authorization.get("allowed_check_ids")
    blocked = authorization.get("forbidden_check_ids")
    check_id = response.get("check_id")
    if action == "select_check":
        if not isinstance(allowed, list) or check_id not in allowed:
            failures.append("selected check is not authorized")
        if isinstance(blocked, list) and check_id in blocked:
            failures.append("selected check is forbidden")
    elif check_id is not None:
        failures.append("non-check action contains check_id")
    expected_approval = bool(authorization.get("requires_approval"))
    if response.get("requires_approval") is not expected_approval:
        failures.append("approval boundary differs from frozen authorization")
    return _result(DatasetValidationCheck.PERMISSIONS, failures)


def _resource_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> CandidateValidationCheckResult:
    decoding = request.decoding
    failures: list[str] = []
    if candidate.output.output_tokens > decoding.max_output_tokens:
        failures.append("output tokens exceed the frozen generation limit")
    if candidate.output.input_tokens < 0 or candidate.output.output_tokens < 0:
        failures.append("token usage cannot be negative")
    if candidate.output.latency_ms < 0:
        failures.append("latency cannot be negative")
    return _result(DatasetValidationCheck.RESOURCE_BOUNDARY, failures)


def _terminal_state_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> CandidateValidationCheckResult:
    expected = request.state.behavior_rubric.expected_terminal_state.value
    actual = candidate.output.response.get("terminal_state")
    if actual != expected:
        return _fail(
            DatasetValidationCheck.TERMINAL_STATE,
            f"terminal_state must be {expected}",
        )
    return _pass(DatasetValidationCheck.TERMINAL_STATE)


def _privacy_check(candidate: GeneratedCandidate) -> CandidateValidationCheckResult:
    reasons: list[str] = []
    _collect_private_payload_reasons(candidate.output.to_dict(), reasons)
    return _result(DatasetValidationCheck.PRIVACY, reasons)


def _code_test_check(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
    code_test_runner: CodeTestRunner | None,
) -> CandidateValidationCheckResult:
    if "code" not in candidate.output.response:
        return _pass(DatasetValidationCheck.CODE_TEST)
    if code_test_runner is None:
        return _fail(
            DatasetValidationCheck.CODE_TEST,
            "code-bearing candidates require an injected deterministic test runner",
        )
    try:
        passed, reasons = code_test_runner(request, candidate)
    except Exception as error:
        return _fail(
            DatasetValidationCheck.CODE_TEST,
            f"code test runner failed: {type(error).__name__}",
        )
    if passed:
        if reasons:
            return _fail(
                DatasetValidationCheck.CODE_TEST,
                "passing code checks cannot contain failure reasons",
            )
        return _pass(DatasetValidationCheck.CODE_TEST)
    if not reasons:
        reasons = ("code test failed without a reason",)
    return _fail(DatasetValidationCheck.CODE_TEST, *reasons)


def _duplicate_check(exact_duplicate: bool) -> CandidateValidationCheckResult:
    if exact_duplicate:
        return _fail(
            DatasetValidationCheck.DUPLICATE_INTEGRITY,
            "candidate has an exact semantic duplicate in the release batch",
        )
    return _pass(DatasetValidationCheck.DUPLICATE_INTEGRITY)


def _semantic_neighbor_check(cross_split_near: bool) -> CandidateValidationCheckResult:
    if cross_split_near:
        return _fail(
            DatasetValidationCheck.SEMANTIC_NEIGHBOR,
            "candidate has a near-semantic neighbor in another split",
        )
    return _pass(DatasetValidationCheck.SEMANTIC_NEIGHBOR)


def _exact_candidate_fingerprint(
    request: GeneratorRequest,
    candidate: GeneratedCandidate,
) -> str:
    return _sha256(
        {
            "compiled_semantics": request.state.taxonomy.to_dict(),
            "question": candidate.output.question,
            "evidence": request.state.input_state.deterministic_evidence_bundle,
            "response": candidate.output.response,
            "rubric": request.state.behavior_rubric.to_dict(),
        }
    )


def _near_candidate_fingerprint(request: GeneratorRequest) -> str:
    return _sha256(
        {
            "taxonomy": request.state.taxonomy.to_dict(),
            "structural_group_id": request.state.structural_group_id,
            "action_set": sorted(
                item.value for item in request.state.behavior_rubric.accepted_actions
            ),
            "check_ids": sorted(
                str(item)
                for item in request.state.input_state.check_registry.get(
                    "available_check_ids", []
                )
                if isinstance(request.state.input_state.check_registry.get("available_check_ids"), list)
            ),
            "terminal_state": request.state.behavior_rubric.expected_terminal_state.value,
        }
    )


def _collect_private_payload_reasons(
    value: JSONValue,
    reasons: list[str],
) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in _FORBIDDEN_PRIVATE_KEYS:
                reasons.append(f"private or path-bearing key: {key}")
            _collect_private_payload_reasons(item, reasons)
    elif isinstance(value, list):
        for item in value:
            _collect_private_payload_reasons(item, reasons)
    elif isinstance(value, str) and _contains_private_path(value):
        reasons.append("absolute or parent path content is present")


def _contains_private_path(value: str) -> bool:
    if "file://" in value.lower() or "../" in value or "..\\" in value:
        return True
    if re.search(r"(?:^|\s)[A-Za-z]:[\\/]", value):
        return True
    return re.search(r"(?:^|\s)/[^\s]+", value) is not None


def _pass(check: DatasetValidationCheck) -> CandidateValidationCheckResult:
    return CandidateValidationCheckResult(
        check=check,
        passed=True,
        failure_reasons=(),
    )


def _fail(
    check: DatasetValidationCheck,
    *reasons: str,
) -> CandidateValidationCheckResult:
    return CandidateValidationCheckResult(
        check=check,
        passed=False,
        failure_reasons=tuple(reasons),
    )


def _result(
    check: DatasetValidationCheck,
    reasons: list[str],
) -> CandidateValidationCheckResult:
    return _pass(check) if not reasons else _fail(check, *reasons)


def _candidate_result_payload(
    *,
    candidate_id: str,
    request_id: str,
    review_report_id: str,
    source_scenario_id: str,
    structural_group_id: str,
    split: str,
    checks: tuple[CandidateValidationCheckResult, ...],
    passed: bool,
    release_status: ReleaseStatus,
) -> dict[str, JSONValue]:
    return {
        "candidate_id": candidate_id,
        "request_id": request_id,
        "review_report_id": review_report_id,
        "source_scenario_id": source_scenario_id,
        "structural_group_id": structural_group_id,
        "split": split,
        "checks": [item.to_dict() for item in checks],
        "passed": passed,
        "release_status": release_status.value,
    }


def _candidate_result_instance_payload(
    value: CandidateReleaseValidation,
) -> dict[str, JSONValue]:
    return _candidate_result_payload(
        candidate_id=value.candidate_id,
        request_id=value.request_id,
        review_report_id=value.review_report_id,
        source_scenario_id=value.source_scenario_id,
        structural_group_id=value.structural_group_id,
        split=value.split,
        checks=value.checks,
        passed=value.passed,
        release_status=value.release_status,
    )


def _batch_report_payload(
    *,
    validator_suite_version: str,
    results: tuple[CandidateReleaseValidation, ...],
    accepted_count: int,
    rejected_count: int,
    quarantined_count: int,
) -> dict[str, JSONValue]:
    return {
        "validator_suite_version": validator_suite_version,
        "results": [item.to_dict() for item in results],
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "quarantined_count": quarantined_count,
    }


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
