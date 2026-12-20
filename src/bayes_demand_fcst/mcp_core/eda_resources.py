"""Compact, bounded views over persisted Level 1 EDA evidence and review."""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import cast

from bayes_demand_fcst.eda.contracts import JSONValue

MAX_EDA_RESOURCE_BYTES = 65_536
MAX_EDA_RECORD_FILE_BYTES = 1_048_576
MAX_EDA_FINDINGS = 100
MAX_EDA_CHECKS = 100
MAX_EDA_FIGURES = 100
MAX_EDA_REVIEW_ITEMS = 100


class EdaResourceError(ValueError):
    """Raised when a persisted EDA record is invalid or exceeds response bounds."""


def compact_evidence_record(
    record: dict[str, object],
    *,
    expected_run_id: str,
) -> tuple[dict[str, JSONValue], str, tuple[dict[str, JSONValue], ...], tuple[str, ...]]:
    """Return deterministic evidence with local paths removed."""
    evidence = _object(record.get("evidence"), field="evidence")
    run_id = _text(evidence.get("run_id"), field="evidence.run_id")
    if run_id != expected_run_id:
        raise EdaResourceError("Evidence run_id does not match the requested resource.")
    code_revision = _text(evidence.get("code_revision"), field="evidence.code_revision")
    artifact = _compact_artifact(evidence.get("artifact"), field="evidence.artifact")
    artifact_id = cast(str, artifact["artifact_id"])
    sampling = _compact_sampling(evidence.get("sampling"), field="evidence.sampling")

    finding_items = _list(evidence.get("findings"), field="evidence.findings")
    finding_items, warnings = _bounded_list(
        finding_items, limit=MAX_EDA_FINDINGS, label="findings"
    )
    findings = tuple(
        _compact_finding(item, artifact_id=artifact_id, field="evidence.finding")
        for item in finding_items
    )
    finding_ids = tuple(cast(str, finding["finding_id"]) for finding in findings)
    all_finding_ids = tuple(
        _text(
            _object(item, field="evidence.finding").get("finding_id"),
            field="evidence.finding.finding_id",
        )
        for item in _list(evidence.get("findings"), field="evidence.findings")
    )
    if len(set(all_finding_ids)) != len(all_finding_ids):
        raise EdaResourceError("Evidence contains duplicate finding IDs.")

    allowed_check_items = _list(
        evidence.get("allowed_checks"), field="evidence.allowed_checks"
    )
    allowed_check_items, check_warnings = _bounded_list(
        allowed_check_items, limit=MAX_EDA_CHECKS, label="allowed checks"
    )
    warnings += check_warnings
    allowed_checks = tuple(
        _object(item, field="evidence.allowed_check") for item in allowed_check_items
    )
    allowed_check_ids = tuple(
        _text(check.get("check_id"), field="evidence.allowed_check.check_id")
        for check in allowed_checks
    )
    if len(set(allowed_check_ids)) != len(allowed_check_ids):
        raise EdaResourceError("Evidence contains duplicate allowed check IDs.")

    executed_items = _list(
        evidence.get("executed_checks", []), field="evidence.executed_checks"
    )
    executed_check_count = len(executed_items)
    executed_items, executed_warnings = _bounded_list(
        executed_items, limit=MAX_EDA_CHECKS, label="executed checks"
    )
    warnings += executed_warnings
    executed_checks = tuple(
        _compact_executed_check(item, artifact_id=artifact_id)
        for item in executed_items
    )

    figure_items = _list(evidence.get("figures", []), field="evidence.figures")
    figure_count = len(figure_items)
    figure_items, figure_warnings = _bounded_list(
        figure_items, limit=MAX_EDA_FIGURES, label="figures"
    )
    warnings += figure_warnings
    figures = tuple(_compact_figure(item) for item in figure_items)

    value: dict[str, JSONValue] = {
        "schema_version": 1,
        "resource_type": "eda_evidence",
        "authority": "deterministic_eda_record",
        "run_id": run_id,
        "code_revision": code_revision,
        "artifact_id": artifact_id,
        "artifact": artifact,
        "sampling": sampling,
        "finding_count": len(all_finding_ids),
        "finding_ids": list(finding_ids),
        "findings": list(findings),
        "allowed_check_count": len(_list(evidence.get("allowed_checks"), field="evidence.allowed_checks")),
        "allowed_check_ids": list(allowed_check_ids),
        "allowed_checks": list(allowed_checks),
        "executed_check_count": executed_check_count,
        "executed_checks": list(executed_checks),
        "figure_count": figure_count,
        "figures": list(figures),
    }
    _ensure_bounded(value)
    references = tuple(
        {
            "source": "bayes_demand_fcst.eda.records.load_run_record",
            "resource_id": run_id,
            "finding_id": finding_id,
        }
        for finding_id in finding_ids
    )
    return value, artifact_id, references, warnings


def compact_review_record(
    record: dict[str, object],
    *,
    expected_run_id: str,
) -> tuple[
    dict[str, JSONValue],
    str,
    tuple[str, ...],
    tuple[str, ...],
    bool,
]:
    """Return model interpretation and immutable human review as separate records."""
    evidence, artifact_id, _, evidence_warnings = compact_evidence_record(
        record, expected_run_id=expected_run_id
    )
    raw_evidence = _object(record.get("evidence"), field="evidence")
    known_finding_ids = {
        _text(
            _object(item, field="evidence.finding").get("finding_id"),
            field="evidence.finding.finding_id",
        )
        for item in _list(raw_evidence.get("findings"), field="evidence.findings")
    }
    known_check_ids = {
        _text(
            _object(item, field="evidence.allowed_check").get("check_id"),
            field="evidence.allowed_check.check_id",
        )
        for item in _list(
            raw_evidence.get("allowed_checks"), field="evidence.allowed_checks"
        )
    }
    run_id = cast(str, evidence["run_id"])
    warnings = evidence_warnings
    unresolved: list[str] = []

    raw_response = record.get("agent_response")
    model_interpretation: JSONValue = None
    proposal_ids: set[str] = set()
    if raw_response is None:
        review_status = "not_started"
        unresolved.append("No model interpretation is persisted for this evidence run.")
    else:
        response = _object(raw_response, field="agent_response")
        if _text(response.get("run_id"), field="agent_response.run_id") != run_id:
            raise EdaResourceError("Agent response run_id does not match the evidence run.")
        if (
            _text(response.get("artifact_id"), field="agent_response.artifact_id")
            != artifact_id
        ):
            raise EdaResourceError("Agent response artifact_id does not match the evidence.")
        response, response_warnings, proposal_ids = _compact_agent_response(
            response,
            known_finding_ids=known_finding_ids,
            known_check_ids=known_check_ids,
        )
        warnings += response_warnings
        model_interpretation = {"authority": "model", "record": response}
        review_status = "pending_human_review"
        unresolved.append("Human review is not persisted for the proposed follow-ups.")

    raw_review = record.get("human_review")
    human_review: JSONValue = None
    if raw_review is not None:
        if model_interpretation is None:
            raise EdaResourceError("Human review exists without a model interpretation.")
        review = _object(raw_review, field="human_review")
        _text(review.get("reviewer"), field="human_review.reviewer")
        _text(review.get("reviewed_at_utc"), field="human_review.reviewed_at_utc")
        if _text(review.get("run_id"), field="human_review.run_id") != run_id:
            raise EdaResourceError("Human review run_id does not match the evidence run.")
        all_decisions = _list(review.get("decisions"), field="human_review.decisions")
        all_decision_records = tuple(
            _object(decision, field="human_review.decision")
            for decision in all_decisions
        )
        for decision in all_decision_records:
            _text(decision.get("disposition"), field="human_review.decision.disposition")
            _text(decision.get("rationale"), field="human_review.decision.rationale")
        all_reviewed_proposals = {
            _text(
                decision.get("proposal_id"),
                field="human_review.decision.proposal_id",
            )
            for decision in all_decision_records
        }
        if len(all_decision_records) != len(all_reviewed_proposals):
            raise EdaResourceError("Human review contains duplicate proposal decisions.")
        if all_reviewed_proposals != proposal_ids:
            raise EdaResourceError("Human review does not match agent proposal IDs.")
        decisions, decision_warnings = _bounded_list(
            all_decisions,
            limit=MAX_EDA_REVIEW_ITEMS,
            label="human review decisions",
        )
        warnings += decision_warnings
        decision_records = tuple(
            _object(decision, field="human_review.decision") for decision in decisions
        )
        reviewed_proposals = {
            _text(
                decision.get("proposal_id"),
                field="human_review.decision.proposal_id",
            )
            for decision in decision_records
        }
        if reviewed_proposals != proposal_ids:
            raise EdaResourceError("Human review does not match agent proposal IDs.")
        compact_review = dict(review)
        compact_review["decisions"] = list(decision_records)
        human_review = {"authority": "human", "record": compact_review}
        review_status = "reviewed"
        unresolved.clear()

    value: dict[str, JSONValue] = {
        "schema_version": 1,
        "resource_type": "eda_review",
        "run_id": run_id,
        "artifact_id": artifact_id,
        "finding_ids": evidence["finding_ids"],
        "review_status": review_status,
        "model_interpretation": model_interpretation,
        "human_review": human_review,
    }
    _ensure_bounded(value)
    approval_required = review_status == "pending_human_review"
    return value, artifact_id, warnings, tuple(unresolved), approval_required


def _compact_agent_response(
    response: dict[str, JSONValue],
    *,
    known_finding_ids: set[str],
    known_check_ids: set[str],
) -> tuple[dict[str, JSONValue], tuple[str, ...], set[str]]:
    compact = dict(response)
    warnings: tuple[str, ...] = ()
    for field in ("facts", "hypotheses", "risks"):
        for raw_item in _list(response.get(field), field=f"agent_response.{field}"):
            _validate_finding_refs(
                _object(raw_item, field=f"agent_response.{field}"),
                known_finding_ids=known_finding_ids,
                field=field,
            )
    for field in ("facts", "hypotheses", "risks"):
        items, item_warnings = _bounded_list(
            _list(response.get(field), field=f"agent_response.{field}"),
            limit=MAX_EDA_REVIEW_ITEMS,
            label=field.replace("_", " "),
        )
        warnings += item_warnings
        objects = tuple(_object(item, field=f"agent_response.{field}") for item in items)
        for item in objects:
            _validate_finding_refs(item, known_finding_ids=known_finding_ids, field=field)
        compact[field] = list(objects)

    all_raw_proposals = _list(
        response.get("proposed_followups"),
        field="agent_response.proposed_followups",
    )
    all_proposal_ids: set[str] = set()
    for raw_proposal in all_raw_proposals:
        proposal = _object(raw_proposal, field="agent_response.proposed_followup")
        proposal_id = _text(
            proposal.get("proposal_id"),
            field="agent_response.proposed_followup.proposal_id",
        )
        if proposal_id in all_proposal_ids:
            raise EdaResourceError("Agent response contains duplicate proposal IDs.")
        all_proposal_ids.add(proposal_id)
        _text(
            proposal.get("rationale"),
            field="agent_response.proposed_followup.rationale",
        )
        _object(
            proposal.get("parameters"),
            field="agent_response.proposed_followup.parameters",
        )
        check_id = _text(
            proposal.get("check_id"),
            field="agent_response.proposed_followup.check_id",
        )
        if check_id not in known_check_ids:
            raise EdaResourceError("Agent response references an unknown check ID.")
        _validate_finding_refs(
            proposal, known_finding_ids=known_finding_ids, field="proposed follow-up"
        )
    raw_proposals, proposal_warnings = _bounded_list(
        all_raw_proposals,
        limit=MAX_EDA_REVIEW_ITEMS,
        label="proposed follow-ups",
    )
    warnings += proposal_warnings
    proposals = tuple(
        _object(item, field="agent_response.proposed_followup") for item in raw_proposals
    )
    proposal_ids: set[str] = set()
    for proposal in proposals:
        proposal_id = _text(
            proposal.get("proposal_id"), field="agent_response.proposed_followup.proposal_id"
        )
        if proposal_id in proposal_ids:
            raise EdaResourceError("Agent response contains duplicate proposal IDs.")
        proposal_ids.add(proposal_id)
        check_id = _text(
            proposal.get("check_id"), field="agent_response.proposed_followup.check_id"
        )
        if check_id not in known_check_ids:
            raise EdaResourceError("Agent response references an unknown check ID.")
        _validate_finding_refs(
            proposal, known_finding_ids=known_finding_ids, field="proposed follow-up"
        )
    compact["proposed_followups"] = list(proposals)
    _text(compact.get("stop_rationale"), field="agent_response.stop_rationale")
    return compact, warnings, all_proposal_ids


def _compact_executed_check(value: JSONValue, *, artifact_id: str) -> dict[str, JSONValue]:
    check = _object(value, field="evidence.executed_check")
    result = dict(check)
    result["artifact"] = _compact_artifact(
        check.get("artifact"), field="evidence.executed_check.artifact"
    )
    if cast(str, result["artifact"].get("artifact_id")) != artifact_id:
        raise EdaResourceError("Executed check references a different artifact.")
    result["sampling"] = _compact_sampling(
        check.get("sampling"), field="evidence.executed_check.sampling"
    )
    result["finding"] = _compact_finding(
        check.get("finding"),
        artifact_id=artifact_id,
        field="evidence.executed_check.finding",
    )
    return result


def _compact_finding(
    value: object, *, artifact_id: str, field: str
) -> dict[str, JSONValue]:
    finding = _object(value, field=field)
    _text(finding.get("finding_id"), field=f"{field}.finding_id")
    _text(finding.get("analysis_id"), field=f"{field}.analysis_id")
    _text(finding.get("kind"), field=f"{field}.kind")
    _text(finding.get("summary"), field=f"{field}.summary")
    _object(finding.get("value"), field=f"{field}.value")
    if _text(finding.get("artifact_id"), field=f"{field}.artifact_id") != artifact_id:
        raise EdaResourceError("Finding references a different artifact.")
    return dict(finding)


def _compact_artifact(value: object, *, field: str) -> dict[str, JSONValue]:
    artifact = dict(_object(value, field=field))
    _text(artifact.get("artifact_id"), field=f"{field}.artifact_id")
    artifact.pop("path", None)
    return artifact


def _compact_sampling(value: object, *, field: str) -> dict[str, JSONValue]:
    sampling = dict(_object(value, field=field))
    selected_files = _list(sampling.pop("selected_files", []), field=f"{field}.selected_files")
    sampling["selected_file_count"] = len(selected_files)
    return sampling


def _compact_figure(value: JSONValue) -> dict[str, JSONValue]:
    figure = dict(_object(value, field="evidence.figure"))
    relative = _text(figure.get("path"), field="evidence.figure.path")
    path = PurePosixPath(relative)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.parts
        or path.parts[0] != "figures"
    ):
        raise EdaResourceError("Evidence figure path escapes the run record.")
    _text(figure.get("caption"), field="evidence.figure.caption")
    _text(figure.get("sha256"), field="evidence.figure.sha256")
    return figure


def _validate_finding_refs(
    value: dict[str, JSONValue], *, known_finding_ids: set[str], field: str
) -> None:
    refs = _list(value.get("finding_ids"), field=f"agent_response.{field}.finding_ids")
    unknown = {
        _text(reference, field=f"agent_response.{field}.finding_id")
        for reference in refs
    } - known_finding_ids
    if unknown:
        raise EdaResourceError("Model interpretation references unknown finding IDs.")


def _bounded_list(
    values: list[JSONValue], *, limit: int, label: str
) -> tuple[list[JSONValue], tuple[str, ...]]:
    if len(values) <= limit:
        return values, ()
    return values[:limit], (
        f"Only the first {limit} {label} were included; {len(values) - limit} were omitted.",
    )


def _ensure_bounded(value: dict[str, JSONValue]) -> None:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise EdaResourceError("The compact EDA resource is not JSON-safe.") from error
    if len(encoded) > MAX_EDA_RESOURCE_BYTES:
        raise EdaResourceError("The compact EDA resource exceeds its output limit.")


def _object(value: object, *, field: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise EdaResourceError(f"{field} must be an object.")
    return cast(dict[str, JSONValue], value)


def _list(value: object, *, field: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise EdaResourceError(f"{field} must be a list.")
    return cast(list[JSONValue], value)


def _text(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise EdaResourceError(f"{field} must be a non-empty string.")
    return value
