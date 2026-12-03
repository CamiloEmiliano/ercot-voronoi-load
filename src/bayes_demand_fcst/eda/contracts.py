"""Typed, JSON-serializable contracts for Level 1 agent-assisted EDA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, TypeAlias, cast


JSONScalar: TypeAlias = None | bool | int | float | str
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
FINDING_ID_PATTERN = re.compile(r"finding_[0-9a-f]{16}")


def _json_safe(value: Any) -> JSONValue:
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON contract values cannot contain NaN or infinity")
        return value
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("JSON contract object keys must be strings")
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"Unsupported JSON contract value: {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class JsonContract:
    """Base contract with deterministic JSON-compatible serialization."""

    def to_dict(self) -> dict[str, JSONValue]:
        return cast(dict[str, JSONValue], _json_safe(asdict(self)))


class FindingKind(StrEnum):
    SCHEMA = "schema"
    TIMESTAMP = "timestamp"
    MISSINGNESS = "missingness"
    DISTRIBUTION = "distribution"
    SEASONALITY = "seasonality"
    CORRELATION = "correlation"
    PROVENANCE = "provenance"


class HumanDisposition(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    DEFER = "defer"


def make_finding_id(artifact_id: str, analysis_id: str, value: object) -> str:
    """Derive a stable finding ID from canonical JSON evidence inputs."""
    if not artifact_id or not analysis_id:
        raise ValueError("artifact_id and analysis_id cannot be empty")
    canonical = json.dumps(
        {
            "artifact_id": artifact_id,
            "analysis_id": analysis_id,
            "value": _json_safe(value),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return f"finding_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def _require_nonempty(value: str, field: str) -> None:
    if not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _validate_finding_ids(finding_ids: tuple[str, ...]) -> None:
    if not finding_ids:
        raise ValueError("finding_ids cannot be empty")
    if any(FINDING_ID_PATTERN.fullmatch(finding_id) is None for finding_id in finding_ids):
        raise ValueError("finding_ids must contain stable finding identifiers")


@dataclass(frozen=True, slots=True)
class ArtifactReference(JsonContract):
    """Identity and integrity metadata for a read-only EDA input."""

    artifact_id: str
    path: str
    format: str
    file_count: int | None = None
    row_count: int | None = None
    sha256: str | None = None
    dvc_hash: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.artifact_id, "artifact_id")
        _require_nonempty(self.path, "path")
        _require_nonempty(self.format, "format")
        if self.file_count is not None and self.file_count < 1:
            raise ValueError("file_count must be positive when provided")
        if self.row_count is not None and self.row_count < 0:
            raise ValueError("row_count cannot be negative")
        if self.sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError("sha256 must be a lowercase hexadecimal SHA-256 digest")


@dataclass(frozen=True, slots=True)
class SamplingMetadata(JsonContract):
    """Explicit selection metadata for finite EDA samples."""

    strategy: str
    ordering: str
    seed: int
    available_rows: int
    selected_rows: int
    selected_files: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        _require_nonempty(self.strategy, "strategy")
        _require_nonempty(self.ordering, "ordering")
        _require_nonempty(self.reason, "reason")
        if self.seed < 0:
            raise ValueError("seed cannot be negative")
        if self.available_rows < 0 or self.selected_rows < 0:
            raise ValueError("available_rows and selected_rows cannot be negative")
        if self.selected_rows > self.available_rows:
            raise ValueError("selected_rows cannot exceed available_rows")
        if not self.selected_files:
            raise ValueError("selected_files cannot be empty")
        if any(not path.strip() for path in self.selected_files):
            raise ValueError("selected_files cannot contain empty paths")


@dataclass(frozen=True, slots=True)
class Finding(JsonContract):
    """One deterministic EDA result with a stable citation ID."""

    finding_id: str
    kind: FindingKind
    artifact_id: str
    analysis_id: str
    summary: str
    value: dict[str, JSONValue]

    @classmethod
    def create(
        cls,
        *,
        kind: FindingKind,
        artifact_id: str,
        analysis_id: str,
        summary: str,
        value: dict[str, JSONValue],
    ) -> Finding:
        return cls(
            finding_id=make_finding_id(artifact_id, analysis_id, value),
            kind=kind,
            artifact_id=artifact_id,
            analysis_id=analysis_id,
            summary=summary,
            value=value,
        )

    def __post_init__(self) -> None:
        if FINDING_ID_PATTERN.fullmatch(self.finding_id) is None:
            raise ValueError("finding_id must be a stable finding identifier")
        _require_nonempty(self.artifact_id, "artifact_id")
        _require_nonempty(self.analysis_id, "analysis_id")
        _require_nonempty(self.summary, "summary")
        if not isinstance(self.kind, FindingKind):
            raise TypeError("kind must be a FindingKind")
        expected_id = make_finding_id(self.artifact_id, self.analysis_id, self.value)
        if self.finding_id != expected_id:
            raise ValueError("finding_id does not match the deterministic evidence inputs")


@dataclass(frozen=True, slots=True)
class FigureReference(JsonContract):
    """A persisted figure copied into one EDA run record."""

    path: str
    caption: str
    sha256: str

    def __post_init__(self) -> None:
        _require_nonempty(self.path, "path")
        _require_nonempty(self.caption, "caption")
        path = Path(self.path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("figure path must stay within the run directory")
        if re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError("sha256 must be a lowercase hexadecimal SHA-256 digest")


@dataclass(frozen=True, slots=True)
class ProfileBundle(JsonContract):
    """Artifact identity, sampling metadata, and deterministic EDA findings."""

    artifact: ArtifactReference
    sampling: SamplingMetadata
    findings: tuple[Finding, ...]

    def __post_init__(self) -> None:
        if not self.findings:
            raise ValueError("ProfileBundle findings cannot be empty")
        if any(finding.artifact_id != self.artifact.artifact_id for finding in self.findings):
            raise ValueError("ProfileBundle findings must reference the bundled artifact")
        finding_ids = [finding.finding_id for finding in self.findings]
        if len(set(finding_ids)) != len(finding_ids):
            raise ValueError("ProfileBundle findings contain duplicate finding IDs")
        if self.sampling.available_rows != self.artifact.row_count and self.artifact.row_count is not None:
            raise ValueError("ProfileBundle sampling row count must match artifact row count")


@dataclass(frozen=True, slots=True)
class CheckRequest(JsonContract):
    """A bounded request against one registered read-only EDA check."""

    check_id: str
    artifact_id: str
    parameters: dict[str, JSONValue]
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.check_id, "check_id")
        _require_nonempty(self.artifact_id, "artifact_id")
        _json_safe(self.parameters)
        _validate_finding_ids(self.finding_ids)


@dataclass(frozen=True, slots=True)
class CheckResult(JsonContract):
    """Deterministic result and interpretation limits from a registered check."""

    check_id: str
    artifact: ArtifactReference
    sampling: SamplingMetadata
    finding: Finding
    can_support: str
    cannot_support: str

    def __post_init__(self) -> None:
        _require_nonempty(self.check_id, "check_id")
        _require_nonempty(self.can_support, "can_support")
        _require_nonempty(self.cannot_support, "cannot_support")
        if self.finding.artifact_id != self.artifact.artifact_id:
            raise ValueError("CheckResult finding must reference the result artifact")


@dataclass(frozen=True, slots=True)
class HandoffContext(JsonContract):
    """Compact deterministic context supplied to any agent provider."""

    run_id: str
    artifact_id: str
    artifact: dict[str, JSONValue]
    sampling: dict[str, JSONValue]
    findings: tuple[Finding, ...]
    allowed_checks: tuple[dict[str, JSONValue], ...]
    response_fields: tuple[str, ...]
    guardrails: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.run_id, "run_id")
        _require_nonempty(self.artifact_id, "artifact_id")
        if not self.findings:
            raise ValueError("HandoffContext findings cannot be empty")
        if any(finding.artifact_id != self.artifact_id for finding in self.findings):
            raise ValueError("HandoffContext findings must reference the context artifact")


@dataclass(frozen=True, slots=True)
class AgentFact(JsonContract):
    statement: str
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.statement, "statement")
        _validate_finding_ids(self.finding_ids)


@dataclass(frozen=True, slots=True)
class AgentHypothesis(JsonContract):
    proposition: str
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.proposition, "proposition")
        _validate_finding_ids(self.finding_ids)


@dataclass(frozen=True, slots=True)
class AgentRisk(JsonContract):
    description: str
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.description, "description")
        _validate_finding_ids(self.finding_ids)


@dataclass(frozen=True, slots=True)
class ProposedFollowUp(JsonContract):
    proposal_id: str
    check_id: str
    parameters: dict[str, JSONValue]
    rationale: str
    finding_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.proposal_id, "proposal_id")
        _require_nonempty(self.check_id, "check_id")
        _require_nonempty(self.rationale, "rationale")
        _validate_finding_ids(self.finding_ids)


@dataclass(frozen=True, slots=True)
class AgentResponse(JsonContract):
    """Schema-validated model interpretation over deterministic findings."""

    run_id: str
    artifact_id: str
    facts: tuple[AgentFact, ...]
    hypotheses: tuple[AgentHypothesis, ...]
    risks: tuple[AgentRisk, ...]
    proposed_followups: tuple[ProposedFollowUp, ...]
    stop_rationale: str

    def __post_init__(self) -> None:
        _require_nonempty(self.run_id, "run_id")
        _require_nonempty(self.artifact_id, "artifact_id")
        _require_nonempty(self.stop_rationale, "stop_rationale")
        proposal_ids = [proposal.proposal_id for proposal in self.proposed_followups]
        if len(set(proposal_ids)) != len(proposal_ids):
            raise ValueError("AgentResponse contains duplicate proposal_id values")


@dataclass(frozen=True, slots=True)
class HumanDecision(JsonContract):
    proposal_id: str
    disposition: HumanDisposition
    rationale: str

    def __post_init__(self) -> None:
        _require_nonempty(self.proposal_id, "proposal_id")
        _require_nonempty(self.rationale, "rationale")
        if not isinstance(self.disposition, HumanDisposition):
            raise TypeError("disposition must be a HumanDisposition")


@dataclass(frozen=True, slots=True)
class HumanReview(JsonContract):
    """Persisted human disposition for one agent-review run."""

    run_id: str
    reviewer: str
    reviewed_at_utc: datetime
    decisions: tuple[HumanDecision, ...]

    def __post_init__(self) -> None:
        _require_nonempty(self.run_id, "run_id")
        _require_nonempty(self.reviewer, "reviewer")
        offset = self.reviewed_at_utc.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            raise ValueError("reviewed_at_utc must be UTC-aware")
        proposal_ids = [decision.proposal_id for decision in self.decisions]
        if len(set(proposal_ids)) != len(proposal_ids):
            raise ValueError("HumanReview contains duplicate proposal decisions")
