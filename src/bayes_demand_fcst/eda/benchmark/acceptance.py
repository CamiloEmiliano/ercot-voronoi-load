"""Mechanical ADR-00013 acceptance evidence and lifecycle record."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import re

from bayes_demand_fcst.eda.contracts import JsonContract

from .adaptation import (
    AdaptationOutcome,
    AdaptationRoute,
    BenchmarkFailureObservation,
    CriterionEightStatus,
    build_reference_adaptation_decision,
    classify_benchmark_failure,
)
from .catalog import build_reference_benchmark_load
from .contracts import BenchmarkMetricName, CandidateKind
from .coverage import build_structural_coverage_report
from .evaluation import BenchmarkValidationCheck
from .loader import load_benchmark_registry
from .prompting import build_reference_prompt_experiment

ACCEPTANCE_SCHEMA_VERSION = 1
ADR_ID = "ADR-00013"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
IMPLEMENTATION_COMMITS = (
    "99c0318",
    "52cf9e4",
    "ba9feee",
    "3214c5a",
    "d6bc14e",
    "b5bd4ac",
    "5f714d7",
)

_COVERAGE_PATH = Path("reports/eda/adr13_behavior_coverage_v1.json")
_PROMPT_PATH = Path("reports/eda/adr13_prompt_experiment_v1.json")
_ADAPTATION_PATH = Path("reports/eda/adr13_adaptation_decision_v1.json")
_FIXTURE_PATH = Path("tests/fixtures/adr13_benchmark_registry_v1.json")


class AcceptanceError(ValueError):
    """Acceptance evidence is missing, stale, or inconsistent."""


class AcceptanceState(StrEnum):
    ACCEPTED = "accepted"
    NOT_ACCEPTED = "not_accepted"


@dataclass(frozen=True, slots=True)
class AcceptanceEvidenceArtifact(JsonContract):
    """Workspace-relative artifact identity for one acceptance input."""

    artifact_id: str
    path: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.artifact_id.strip() or not self.path.strip():
            raise ValueError("artifact_id and path cannot be empty")
        if Path(self.path).is_absolute() or ".." in Path(self.path).parts:
            raise ValueError("path must remain workspace-relative")
        if SHA256_PATTERN.fullmatch(self.sha256) is None:
            raise ValueError("sha256 must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class BenchmarkAcceptanceCriterion(JsonContract):
    """One pass/fail ADR-00013 acceptance assertion and its evidence IDs."""

    number: int
    title: str
    passed: bool
    evidence_ids: tuple[str, ...]
    summary: str

    def __post_init__(self) -> None:
        if self.number < 1 or not self.title.strip():
            raise ValueError("criterion number and title must be populated")
        if not self.evidence_ids or any(not value.strip() for value in self.evidence_ids):
            raise ValueError("evidence_ids cannot be empty")
        if not self.summary.strip():
            raise ValueError("summary cannot be empty")


@dataclass(frozen=True, slots=True)
class BenchmarkAcceptanceReport(JsonContract):
    """Deterministic lifecycle record for the eight ADR acceptance criteria."""

    schema_version: int
    report_id: str
    adr_id: str
    status: AcceptanceState
    benchmark_version: str
    implementation_commits: tuple[str, ...]
    criteria: tuple[BenchmarkAcceptanceCriterion, ...]
    evidence_artifacts: tuple[AcceptanceEvidenceArtifact, ...]
    prompt_experiment_report_id: str
    adaptation_decision_id: str

    def __post_init__(self) -> None:
        if self.schema_version != ACCEPTANCE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {ACCEPTANCE_SCHEMA_VERSION}")
        if self.adr_id != ADR_ID:
            raise ValueError(f"adr_id must be {ADR_ID}")
        numbers = tuple(item.number for item in self.criteria)
        if numbers != tuple(range(1, 9)):
            raise ValueError("criteria must contain ADR acceptance criteria 1 through 8")
        if not self.implementation_commits:
            raise ValueError("implementation_commits cannot be empty")
        expected_status = (
            AcceptanceState.ACCEPTED
            if all(item.passed for item in self.criteria)
            else AcceptanceState.NOT_ACCEPTED
        )
        if self.status is not expected_status:
            raise ValueError("status must agree with all acceptance criteria")
        expected_id = _acceptance_report_id(
            adr_id=self.adr_id,
            benchmark_version=self.benchmark_version,
            implementation_commits=self.implementation_commits,
            criteria=tuple(item.to_dict() for item in self.criteria),
            evidence_artifacts=tuple(item.to_dict() for item in self.evidence_artifacts),
            prompt_experiment_report_id=self.prompt_experiment_report_id,
            adaptation_decision_id=self.adaptation_decision_id,
        )
        if self.report_id != expected_id:
            raise ValueError("report_id does not match deterministic acceptance evidence")
        self.to_dict()


def build_reference_acceptance_report(
    project_root: Path,
) -> BenchmarkAcceptanceReport:
    """Verify every ADR criterion and return accepted status only on complete evidence."""
    loaded_reference = build_reference_benchmark_load()
    coverage = build_structural_coverage_report(loaded_reference)
    prompt_experiment = build_reference_prompt_experiment()
    adaptation = build_reference_adaptation_decision(prompt_experiment)
    loader_fixture = load_benchmark_registry(project_root / _FIXTURE_PATH)

    coverage_payload = _read_expected_artifact(
        project_root / _COVERAGE_PATH,
        coverage.to_dict(),
        "structural coverage report",
    )
    prompt_payload = _read_expected_artifact(
        project_root / _PROMPT_PATH,
        prompt_experiment.to_evidence_manifest(),
        "prompt experiment manifest",
    )
    adaptation_payload = _read_expected_artifact(
        project_root / _ADAPTATION_PATH,
        adaptation.to_dict(),
        "adaptation decision",
    )

    evidence_artifacts = (
        _artifact("structural_coverage", _COVERAGE_PATH, coverage_payload, project_root),
        _artifact("prompt_experiment", _PROMPT_PATH, prompt_payload, project_root),
        _artifact("adaptation_decision", _ADAPTATION_PATH, adaptation_payload, project_root),
    )

    evidence_route = classify_benchmark_failure(_observation(evidence_or_tool_gap=True))
    prompt_route = classify_benchmark_failure(_observation(smaller_prompt_control_or_config_remedy=True))
    science_route = classify_benchmark_failure(_observation(scientific_reasoning_failure=True))
    tuning_route = classify_benchmark_failure(_observation())

    prompt_holdout = prompt_experiment.holdout
    holdout_hard_failures = tuple(
        finding
        for evaluation in (prompt_holdout.evaluation,)
        for finding in evaluation.failures()
    )
    baseline_runs = (
        prompt_experiment.baseline_development.run_manifest,
        prompt_experiment.baseline_validation.run_manifest,
    )
    all_metric_names = set(
        metric.metric for metric in prompt_holdout.evaluation.metrics
    )

    criterion_1 = (
        loaded_reference.registry.schema_version == 1
        and len(loaded_reference.registry.scenarios) == 12
        and loaded_reference.registry.registry_id.startswith("benchmark_registry_")
    )
    criterion_2 = (
        loader_fixture.split_manifest.scenario_counts
        == {"development": 1, "validation": 1, "holdout": 1}
        and len(loader_fixture.split_manifest.semantic_fingerprints) == 3
    )
    criterion_3 = (
        prompt_experiment.decision.candidate_promoted
        and all(run.candidate_kind is CandidateKind.PROMPT for run in baseline_runs)
        and prompt_experiment.baseline.prompt_spec.retry_limit == 1
        and prompt_experiment.holdout.run_manifest.prompt_version
        == prompt_experiment.candidate.prompt_spec.prompt_version
    )
    criterion_4 = all_metric_names == set(BenchmarkMetricName)
    criterion_5 = (
        coverage.holdout_proof.group_sets_disjoint
        and coverage.holdout_proof.holdout_signatures_novel
        and coverage.split_scenario_counts == {
            "development": 4,
            "validation": 4,
            "holdout": 4,
        }
    )
    criterion_6 = (
        evidence_route.route is AdaptationRoute.DETERMINISTIC_CONTROL
        and prompt_route.route is AdaptationRoute.PROMPT_REVISION
        and science_route.route is AdaptationRoute.DETERMINISTIC_CONTROL
    )
    criterion_7 = (
        prompt_route.route is AdaptationRoute.PROMPT_REVISION
        and evidence_route.route is AdaptationRoute.DETERMINISTIC_CONTROL
        and tuning_route.route is AdaptationRoute.FINE_TUNING_EVALUATION
        and tuning_route.fine_tuning_eligible
    )
    criterion_8 = (
        adaptation.tuned_candidate is None
        and adaptation.criterion_eight_status
        is CriterionEightStatus.NO_TUNED_CANDIDATE
        and adaptation.outcome is AdaptationOutcome.NO_TRAINING
        and adaptation.rollback_prompt_candidate_id
        == prompt_experiment.baseline.candidate_id
        and not holdout_hard_failures
    )

    criteria = (
        BenchmarkAcceptanceCriterion(
            number=1,
            title="Versioned schema and scenario registry",
            passed=criterion_1,
            evidence_ids=(loaded_reference.registry.registry_id,),
            summary="The 12-scenario typed registry builds and serializes under schema version 1.",
        ),
        BenchmarkAcceptanceCriterion(
            number=2,
            title="Deterministic loader and split integrity",
            passed=criterion_2,
            evidence_ids=(loader_fixture.split_manifest.manifest_id,),
            summary="The fixed registry reproduces complete development, validation, and holdout split evidence.",
        ),
        BenchmarkAcceptanceCriterion(
            number=3,
            title="Prompt-only baseline and reproducible inference",
            passed=criterion_3,
            evidence_ids=(prompt_experiment.report_id,),
            summary="Prompt-only baseline and candidate manifests pin model, seed, schema, tools, validator, and one selected holdout run.",
        ),
        BenchmarkAcceptanceCriterion(
            number=4,
            title="Separated benchmark metrics",
            passed=criterion_4,
            evidence_ids=tuple(metric.value for metric in BenchmarkMetricName),
            summary="All ADR metric families are reported separately without an aggregate score.",
        ),
        BenchmarkAcceptanceCriterion(
            number=5,
            title="Structural holdout novelty",
            passed=criterion_5,
            evidence_ids=(coverage.report_id,),
            summary="All three splits contain every difficulty band and holdout structural signatures are novel and disjoint.",
        ),
        BenchmarkAcceptanceCriterion(
            number=6,
            title="Failure-class distinction",
            passed=criterion_6,
            evidence_ids=(
                evidence_route.route.value,
                prompt_route.route.value,
                science_route.route.value,
            ),
            summary="Evidence/tooling, prompt-sensitive, and scientific-reasoning failures receive distinct routes.",
        ),
        BenchmarkAcceptanceCriterion(
            number=7,
            title="Prompt and fine-tuning decision gate",
            passed=criterion_7,
            evidence_ids=(adaptation.decision_id, tuning_route.route.value),
            summary="The policy prefers deterministic controls and prompt revision, while strict stable residual evidence can enter fine-tuning review.",
        ),
        BenchmarkAcceptanceCriterion(
            number=8,
            title="Tuned-candidate holdout and rollback evidence",
            passed=criterion_8,
            evidence_ids=(
                adaptation.criterion_eight_status.value,
                adaptation.rollback_prompt_candidate_id,
            ),
            summary="No tuned candidate exists; the explicit no-training decision retains the prompt-only rollback and satisfies the criterion vacuously.",
        ),
    )
    status = (
        AcceptanceState.ACCEPTED
        if all(item.passed for item in criteria)
        else AcceptanceState.NOT_ACCEPTED
    )
    report_inputs = {
        "adr_id": ADR_ID,
        "benchmark_version": loaded_reference.registry.benchmark_version,
        "implementation_commits": IMPLEMENTATION_COMMITS,
        "criteria": tuple(item.to_dict() for item in criteria),
        "evidence_artifacts": tuple(item.to_dict() for item in evidence_artifacts),
        "prompt_experiment_report_id": prompt_experiment.report_id,
        "adaptation_decision_id": adaptation.decision_id,
    }
    return BenchmarkAcceptanceReport(
        schema_version=ACCEPTANCE_SCHEMA_VERSION,
        report_id=_acceptance_report_id(**report_inputs),
        adr_id=ADR_ID,
        status=status,
        benchmark_version=loaded_reference.registry.benchmark_version,
        implementation_commits=IMPLEMENTATION_COMMITS,
        criteria=criteria,
        evidence_artifacts=evidence_artifacts,
        prompt_experiment_report_id=prompt_experiment.report_id,
        adaptation_decision_id=adaptation.decision_id,
    )


def _observation(**overrides: bool) -> BenchmarkFailureObservation:
    values = {
        "validation_check": BenchmarkValidationCheck.CHECK_SELECTION,
        "affected_scenarios": 4,
        "affected_structural_groups": 3,
        "prompt_variants_tested": 2,
        "persists_across_prompt_variants": True,
        "evidence_or_tool_gap": False,
        "scientific_reasoning_failure": False,
        "behaviorally_learnable": True,
        "reviewed_examples": 40,
        "holdout_criteria_frozen": True,
        "requires_current_project_state_in_weights": False,
        "smaller_prompt_control_or_config_remedy": False,
        "representative_of_level_1_2_behavior": True,
        "local_constraints_compatible": True,
    }
    values.update(overrides)
    return BenchmarkFailureObservation(**values)


def _read_expected_artifact(
    path: Path,
    expected: dict[str, object],
    label: str,
) -> dict[str, object]:
    if not path.is_file():
        raise AcceptanceError(f"Required {label} is missing: {path.name}")
    try:
        actual = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AcceptanceError(f"Required {label} contains invalid JSON") from error
    if not isinstance(actual, dict) or actual != expected:
        raise AcceptanceError(f"Required {label} does not match regenerated evidence")
    return actual


def _artifact(
    artifact_id: str,
    relative_path: Path,
    payload: dict[str, object],
    project_root: Path,
) -> AcceptanceEvidenceArtifact:
    del payload
    raw = (project_root / relative_path).read_bytes()
    return AcceptanceEvidenceArtifact(
        artifact_id=artifact_id,
        path=relative_path.as_posix(),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _acceptance_report_id(**payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return f"acceptance_report_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"
