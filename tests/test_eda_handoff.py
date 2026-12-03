from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bayes_demand_fcst.eda import (
    AgentResponse,
    HandoffContext,
    build_handoff_context,
    make_run_id,
    profile_parquet_artifact,
    save_agent_response,
    save_evidence_record,
    validate_agent_handoff,
)


FIXTURE_PATH = Path(__file__).parents[1] / "tests" / "fixtures" / "eda_panel.parquet"


def _bundle_and_payload() -> tuple[Any, dict[str, Any]]:
    bundle = profile_parquet_artifact(FIXTURE_PATH, artifact_id="eda_panel_fixture")
    timestamp = next(finding for finding in bundle.findings if finding.kind.value == "timestamp")
    payload = {
        "run_id": "eda_1234567890abcdef",
        "artifact_id": bundle.artifact.artifact_id,
        "facts": [
            {
                "statement": "The sampled timestamps are hourly with no duplicates.",
                "finding_ids": [timestamp.finding_id],
            }
        ],
        "hypotheses": [
            {
                "proposition": "A broader sample may reveal seasonal timestamp defects.",
                "finding_ids": [timestamp.finding_id],
            }
        ],
        "risks": [],
        "proposed_followups": [
            {
                "proposal_id": "proposal_gap_inspection",
                "check_id": "inspect_timestamp_gaps",
                "parameters": {"max_gap_hours": 6},
                "rationale": "Verify gap behavior on the same artifact.",
                "finding_ids": [timestamp.finding_id],
            }
        ],
        "stop_rationale": "The proposed registered check is sufficient for this review.",
    }
    return bundle, payload


def test_build_handoff_context_is_compact_and_provider_independent() -> None:
    bundle, _ = _bundle_and_payload()

    context = build_handoff_context(
        bundle,
        run_id="eda_1234567890abcdef",
        max_findings=2,
    )
    payload = context.to_dict()

    assert isinstance(context, HandoffContext)
    assert payload["run_id"] == "eda_1234567890abcdef"
    assert payload["artifact_id"] == "eda_panel_fixture"
    assert len(payload["findings"]) == 2
    assert {check["check_id"] for check in payload["allowed_checks"]} == {
        "inspect_timestamp_gaps",
        "summarize_load_by_hour",
        "summarize_temperature_bands",
    }
    assert "runner" not in json.dumps(payload, sort_keys=True)
    assert payload["response_fields"] == [
        "facts",
        "hypotheses",
        "risks",
        "proposed_followups",
        "stop_rationale",
    ]


def test_validate_agent_handoff_accepts_mapping_and_json() -> None:
    bundle, payload = _bundle_and_payload()

    from_mapping = validate_agent_handoff(
        payload,
        bundle=bundle,
        run_id="eda_1234567890abcdef",
    )
    from_json = validate_agent_handoff(
        json.dumps(payload),
        bundle=bundle,
        run_id="eda_1234567890abcdef",
    )

    assert isinstance(from_mapping, AgentResponse)
    assert from_mapping == from_json
    assert from_mapping.proposed_followups[0].check_id == "inspect_timestamp_gaps"


def test_validated_handoff_persists_without_executing_followups(
    tmp_path: Path, monkeypatch
) -> None:
    bundle, payload = _bundle_and_payload()
    run_id = make_run_id(bundle, code_revision="stage5-test")
    payload["run_id"] = run_id

    def fail_if_executed(*args, **kwargs):
        raise AssertionError("handoff validation must not execute registered checks")

    monkeypatch.setattr(
        "bayes_demand_fcst.eda.checks.execute_registered_check", fail_if_executed
    )
    response = validate_agent_handoff(payload, bundle=bundle, run_id=run_id)
    run_dir = save_evidence_record(
        tmp_path,
        bundle,
        code_revision="stage5-test",
        run_id=run_id,
    )
    response_path = save_agent_response(run_dir, response)

    assert response_path.exists()
    assert json.loads(response_path.read_text(encoding="utf-8"))["run_id"] == run_id


def test_validate_agent_handoff_rejects_unexpected_and_missing_fields() -> None:
    bundle, payload = _bundle_and_payload()
    unexpected = {**payload, "python_code": "raise RuntimeError"}
    missing = {key: value for key, value in payload.items() if key != "stop_rationale"}

    with pytest.raises(ValueError, match="unexpected field"):
        validate_agent_handoff(unexpected, bundle=bundle, run_id=payload["run_id"])
    with pytest.raises(ValueError, match="missing field"):
        validate_agent_handoff(missing, bundle=bundle, run_id=payload["run_id"])


def test_validate_agent_handoff_rejects_unknown_evidence_references() -> None:
    bundle, payload = _bundle_and_payload()
    payload["facts"][0]["finding_ids"] = ["finding_aaaaaaaaaaaaaaaa"]

    with pytest.raises(ValueError, match="unknown finding_id"):
        validate_agent_handoff(payload, bundle=bundle, run_id=payload["run_id"])


def test_validate_agent_handoff_rejects_unregistered_checks_and_invalid_parameters() -> None:
    bundle, payload = _bundle_and_payload()
    followup = payload["proposed_followups"][0]
    followup["check_id"] = "run_arbitrary_python"
    with pytest.raises(ValueError, match="unknown check_id"):
        validate_agent_handoff(payload, bundle=bundle, run_id=payload["run_id"])

    followup["check_id"] = "inspect_timestamp_gaps"
    followup["parameters"] = {"max_gap_hours": 10_000}
    with pytest.raises(ValueError, match="between"):
        validate_agent_handoff(payload, bundle=bundle, run_id=payload["run_id"])


def test_validate_agent_handoff_rejects_artifact_run_mismatch_and_causal_facts() -> None:
    bundle, payload = _bundle_and_payload()
    payload["artifact_id"] = "unregistered_artifact"
    with pytest.raises(ValueError, match="artifact_id"):
        validate_agent_handoff(payload, bundle=bundle, run_id=payload["run_id"])

    payload["artifact_id"] = bundle.artifact.artifact_id
    payload["facts"][0]["statement"] = "Temperature causes the observed load pattern."
    with pytest.raises(ValueError, match="causal claim"):
        validate_agent_handoff(payload, bundle=bundle, run_id=payload["run_id"])

    payload["facts"][0]["statement"] = "The sampled timestamps are hourly."
    with pytest.raises(ValueError, match="run_id"):
        validate_agent_handoff(payload, bundle=bundle, run_id="eda_aaaaaaaaaaaaaaaa")


def test_validate_agent_handoff_rejects_invalid_json_and_non_object_payload() -> None:
    bundle, payload = _bundle_and_payload()

    with pytest.raises(ValueError, match="valid JSON"):
        validate_agent_handoff("not-json", bundle=bundle, run_id=payload["run_id"])
    with pytest.raises(ValueError, match="JSON object"):
        validate_agent_handoff("[]", bundle=bundle, run_id=payload["run_id"])
