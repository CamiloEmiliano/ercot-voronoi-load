"""Provider-independent validation for Level 1 agent handoffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from .checks import list_registered_checks, validate_registered_request
from .contracts import (
    AgentFact,
    AgentHypothesis,
    AgentResponse,
    AgentRisk,
    CheckRequest,
    HandoffContext,
    ProfileBundle,
    ProposedFollowUp,
)


RESPONSE_FIELDS = (
    "facts",
    "hypotheses",
    "risks",
    "proposed_followups",
    "stop_rationale",
)
TOP_LEVEL_FIELDS = ("run_id", "artifact_id", *RESPONSE_FIELDS)
CAUSAL_FACT_PATTERN = re.compile(
    r"\b(caus(?:e|es|ed|ing|al|ality)|because|due to|drives?|leads? to)\b",
    flags=re.IGNORECASE,
)


def _as_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _as_sequence(value: object, label: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a JSON array")
    return value


def _exact_fields(value: Mapping[str, Any], fields: set[str], label: str) -> None:
    unexpected = sorted(set(value) - fields)
    missing = sorted(fields - set(value))
    if unexpected:
        raise ValueError(f"{label} has unexpected field: {unexpected[0]}")
    if missing:
        raise ValueError(f"{label} is missing field: {missing[0]}")


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _finding_ids(value: object, *, known: set[str], field: str) -> tuple[str, ...]:
    items = _as_sequence(value, field)
    if not items:
        raise ValueError(f"{field} cannot be empty")
    finding_ids = tuple(_text(item, field) for item in items)
    unknown = set(finding_ids) - known
    if unknown:
        raise ValueError(f"{field} references unknown finding_id: {sorted(unknown)[0]}")
    return finding_ids


def _parse_payload(payload: str | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(payload, str):
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ValueError("Agent handoff must contain valid JSON") from error
        return _as_mapping(decoded, "Agent handoff")
    return _as_mapping(payload, "Agent handoff")


def build_handoff_context(
    bundle: ProfileBundle,
    *,
    run_id: str,
    max_findings: int = 12,
) -> HandoffContext:
    """Build compact provider-neutral context from deterministic EDA evidence."""
    if max_findings < 1:
        raise ValueError("max_findings must be positive")
    allowed_checks = tuple(
        check.to_dict()
        for check in list_registered_checks()
        if bundle.artifact.artifact_id in check.allowed_artifacts
    )
    return HandoffContext(
        run_id=run_id,
        artifact_id=bundle.artifact.artifact_id,
        artifact={
            **bundle.artifact.to_dict(),
            "path": "repository-registered-artifact",
        },
        sampling={
            **bundle.sampling.to_dict(),
            "selected_files": ["repository-registered-artifact"],
        },
        findings=tuple(bundle.findings[:max_findings]),
        allowed_checks=allowed_checks,
        response_fields=RESPONSE_FIELDS,
        guardrails=(
            "Facts must cite deterministic finding IDs.",
            "Causal interpretation belongs in hypotheses, not facts.",
            "Follow-ups must use only registered check IDs and parameters.",
            "Arbitrary code, paths, DVC actions, and data mutation are unavailable.",
        ),
    )


def validate_agent_handoff(
    payload: str | Mapping[str, Any],
    *,
    bundle: ProfileBundle,
    run_id: str,
) -> AgentResponse:
    """Validate untrusted model output without executing any proposed follow-up."""
    raw = _parse_payload(payload)
    _exact_fields(raw, set(TOP_LEVEL_FIELDS), "Agent handoff")
    payload_run_id = _text(raw["run_id"], "run_id")
    if payload_run_id != run_id:
        raise ValueError("Agent handoff run_id does not match the active run")
    payload_artifact_id = _text(raw["artifact_id"], "artifact_id")
    if payload_artifact_id != bundle.artifact.artifact_id:
        raise ValueError("Agent handoff artifact_id does not match the evidence bundle")

    known_finding_ids = {finding.finding_id for finding in bundle.findings}
    facts = []
    for index, item_value in enumerate(_as_sequence(raw["facts"], "facts")):
        label = f"facts[{index}]"
        item = _as_mapping(item_value, label)
        _exact_fields(item, {"statement", "finding_ids"}, label)
        statement = _text(item["statement"], f"{label}.statement")
        if CAUSAL_FACT_PATTERN.search(statement):
            raise ValueError(f"{label} contains a causal claim; move it to hypotheses")
        facts.append(
            AgentFact(
                statement=statement,
                finding_ids=_finding_ids(
                    item["finding_ids"], known=known_finding_ids, field=f"{label}.finding_ids"
                ),
            )
        )

    hypotheses = []
    for index, item_value in enumerate(_as_sequence(raw["hypotheses"], "hypotheses")):
        label = f"hypotheses[{index}]"
        item = _as_mapping(item_value, label)
        _exact_fields(item, {"proposition", "finding_ids"}, label)
        hypotheses.append(
            AgentHypothesis(
                proposition=_text(item["proposition"], f"{label}.proposition"),
                finding_ids=_finding_ids(
                    item["finding_ids"], known=known_finding_ids, field=f"{label}.finding_ids"
                ),
            )
        )

    risks = []
    for index, item_value in enumerate(_as_sequence(raw["risks"], "risks")):
        label = f"risks[{index}]"
        item = _as_mapping(item_value, label)
        _exact_fields(item, {"description", "finding_ids"}, label)
        risks.append(
            AgentRisk(
                description=_text(item["description"], f"{label}.description"),
                finding_ids=_finding_ids(
                    item["finding_ids"], known=known_finding_ids, field=f"{label}.finding_ids"
                ),
            )
        )

    followups = []
    for index, item_value in enumerate(
        _as_sequence(raw["proposed_followups"], "proposed_followups")
    ):
        label = f"proposed_followups[{index}]"
        item = _as_mapping(item_value, label)
        _exact_fields(
            item,
            {"proposal_id", "check_id", "parameters", "rationale", "finding_ids"},
            label,
        )
        parameters = dict(_as_mapping(item["parameters"], f"{label}.parameters"))
        finding_ids = _finding_ids(
            item["finding_ids"], known=known_finding_ids, field=f"{label}.finding_ids"
        )
        check_id = _text(item["check_id"], f"{label}.check_id")
        validate_registered_request(
            CheckRequest(
                check_id=check_id,
                artifact_id=bundle.artifact.artifact_id,
                parameters=parameters,
                finding_ids=finding_ids,
            )
        )
        followups.append(
            ProposedFollowUp(
                proposal_id=_text(item["proposal_id"], f"{label}.proposal_id"),
                check_id=check_id,
                parameters=parameters,
                rationale=_text(item["rationale"], f"{label}.rationale"),
                finding_ids=finding_ids,
            )
        )

    return AgentResponse(
        run_id=payload_run_id,
        artifact_id=payload_artifact_id,
        facts=tuple(facts),
        hypotheses=tuple(hypotheses),
        risks=tuple(risks),
        proposed_followups=tuple(followups),
        stop_rationale=_text(raw["stop_rationale"], "stop_rationale"),
    )
