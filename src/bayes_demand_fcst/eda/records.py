"""Restart-safe persistence for Level 1 EDA evidence and review records."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from .checks import list_registered_checks
from .contracts import (
    AgentResponse,
    CheckResult,
    FigureReference,
    HumanReview,
    ProfileBundle,
)


RUN_ID_PATTERN = re.compile(r"eda_[0-9a-f]{16}")


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required run record is missing: {path.name}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Run record contains invalid JSON: {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Run record must contain a JSON object: {path.name}")
    return payload


def _atomic_create_json(path: Path, payload: dict[str, Any], label: str) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    if path.exists():
        existing = _read_json(path)
        if existing != payload:
            raise FileExistsError(f"Run record already contains a different {label}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        try:
            os.link(temporary_name, path)
        except FileExistsError:
            existing = _read_json(path)
            if existing != payload:
                raise FileExistsError(f"Run record already contains a different {label}")
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _atomic_copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _sha256_file(destination) != _sha256_file(source):
            raise FileExistsError(f"Run record already contains a different figure: {destination.name}")
        return
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
        shutil.copyfile(source, temporary_name)
        try:
            os.link(temporary_name, destination)
        except FileExistsError:
            if _sha256_file(destination) != _sha256_file(source):
                raise FileExistsError(
                    f"Run record already contains a different figure: {destination.name}"
                )
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _validate_run_dir(run_dir: Path) -> dict[str, Any]:
    evidence = _read_json(run_dir / "evidence.json")
    run_id = evidence.get("run_id")
    if not isinstance(run_id, str) or RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError("evidence.json contains an invalid run_id")
    return evidence


def make_run_id(bundle: ProfileBundle, *, code_revision: str) -> str:
    """Derive a workspace-portable run ID from evidence and code identity."""
    if not code_revision.strip():
        raise ValueError("code_revision cannot be empty")
    artifact = bundle.artifact.to_dict()
    artifact.pop("path", None)
    sampling = bundle.sampling.to_dict()
    sampling.pop("selected_files", None)
    canonical = _canonical_json(
        {
            "artifact": artifact,
            "sampling": sampling,
            "findings": [finding.to_dict() for finding in bundle.findings],
            "code_revision": code_revision,
        }
    )
    return f"eda_{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:16]}"


def save_evidence_record(
    reports_root: Path,
    bundle: ProfileBundle,
    *,
    code_revision: str,
    run_id: str | None = None,
    executed_checks: tuple[CheckResult, ...] = (),
) -> Path:
    """Persist deterministic EDA evidence without overwriting a conflicting run."""
    expected_run_id = make_run_id(bundle, code_revision=code_revision)
    resolved_run_id = expected_run_id if run_id is None else run_id
    if resolved_run_id != expected_run_id:
        raise ValueError("run_id does not match the evidence and code revision")
    if any(result.artifact.artifact_id != bundle.artifact.artifact_id for result in executed_checks):
        raise ValueError("executed checks must reference the evidence artifact")

    run_dir = reports_root / resolved_run_id
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": resolved_run_id,
        "code_revision": code_revision,
        "artifact": bundle.artifact.to_dict(),
        "sampling": bundle.sampling.to_dict(),
        "findings": [finding.to_dict() for finding in bundle.findings],
        "allowed_checks": [check.to_dict() for check in list_registered_checks()],
        "executed_checks": [result.to_dict() for result in executed_checks],
        "figures": [],
    }
    evidence_path = run_dir / "evidence.json"
    if evidence_path.exists():
        existing = _read_json(evidence_path)
        existing_without_figures = {key: value for key, value in existing.items() if key != "figures"}
        expected_without_figures = {key: value for key, value in payload.items() if key != "figures"}
        if existing_without_figures != expected_without_figures:
            raise FileExistsError("Run record already contains a different evidence record")
        return run_dir
    _atomic_create_json(evidence_path, payload, "evidence record")
    return run_dir


def save_agent_response(run_dir: Path, response: AgentResponse) -> Path:
    """Persist a validated agent response once for a specific evidence run."""
    evidence = _validate_run_dir(run_dir)
    if response.run_id != evidence["run_id"]:
        raise ValueError("Agent response run_id does not match evidence record")
    if response.artifact_id != evidence["artifact"].get("artifact_id"):
        raise ValueError("Agent response artifact_id does not match evidence record")
    finding_ids = {finding["finding_id"] for finding in evidence["findings"]}
    interpreted = (
        *response.facts,
        *response.hypotheses,
        *response.risks,
        *response.proposed_followups,
    )
    for item in interpreted:
        unknown = set(item.finding_ids) - finding_ids
        if unknown:
            raise ValueError(f"Agent response references unknown finding_id: {sorted(unknown)[0]}")
    allowed_check_ids = {check["check_id"] for check in evidence["allowed_checks"]}
    for proposal in response.proposed_followups:
        if proposal.check_id not in allowed_check_ids:
            raise ValueError(f"Agent response proposes unknown check_id: {proposal.check_id}")
    path = run_dir / "agent_response.json"
    _atomic_create_json(path, response.to_dict(), "agent response")
    return path


def save_human_review(run_dir: Path, review: HumanReview) -> Path:
    """Persist one human decision for proposals from the run's agent response."""
    evidence = _validate_run_dir(run_dir)
    if review.run_id != evidence["run_id"]:
        raise ValueError("Human review run_id does not match evidence record")
    response = _read_json(run_dir / "agent_response.json")
    proposal_ids = {proposal["proposal_id"] for proposal in response["proposed_followups"]}
    decision_ids = {decision.proposal_id for decision in review.decisions}
    unknown = decision_ids - proposal_ids
    missing = proposal_ids - decision_ids
    if unknown:
        raise ValueError(f"Human review references unknown proposal_id: {sorted(unknown)[0]}")
    if missing:
        raise ValueError(f"Human review is missing proposal_id: {sorted(missing)[0]}")
    path = run_dir / "human_review.json"
    _atomic_create_json(path, review.to_dict(), "human review")
    return path


def register_figure(run_dir: Path, source: Path, *, caption: str) -> FigureReference:
    """Copy and hash a figure into the run directory and update the evidence manifest."""
    if not source.is_file():
        raise FileNotFoundError(f"Figure source does not exist: {source}")
    evidence = _validate_run_dir(run_dir)
    figure = FigureReference(
        path=f"figures/{source.name}",
        caption=caption,
        sha256=_sha256_file(source),
    )
    existing = [entry for entry in evidence["figures"] if entry.get("path") == figure.path]
    if existing and existing[0] != figure.to_dict():
        raise FileExistsError(f"Run record already contains a different figure: {source.name}")
    _atomic_copy_file(source, run_dir / figure.path)
    if not existing:
        evidence["figures"] = [*evidence["figures"], figure.to_dict()]
        evidence_path = run_dir / "evidence.json"
        old_path = evidence_path
        encoded = json.dumps(evidence, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=run_dir,
            prefix=".evidence.json.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = Path(temporary.name)
        os.replace(temporary_name, old_path)
    return figure


def load_run_record(run_dir: Path) -> dict[str, Any]:
    """Load the evidence record and any persisted agent/human responses."""
    evidence = _validate_run_dir(run_dir)
    record = {"evidence": evidence}
    response_path = run_dir / "agent_response.json"
    if response_path.exists():
        record["agent_response"] = _read_json(response_path)
    review_path = run_dir / "human_review.json"
    if review_path.exists():
        record["human_review"] = _read_json(review_path)
    return record
