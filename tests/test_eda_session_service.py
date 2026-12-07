from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import json
from pathlib import Path
import runpy

import marimo
import pytest

from bayes_demand_fcst.eda import (
    DeterministicInvestigationPlanner,
    InvestigationAction,
    InvestigationActionKind,
    InvestigationStateSlice,
    HumanDisposition,
    InvestigationPhase,
    SessionAdapter,
    SessionConflictError,
    SessionAuthorization,
    SessionBudgets,
    SessionFinalReview,
    SessionRevisionError,
    SessionService,
    SessionServiceError,
    SessionSnapshot,
    SessionToolRequest,
    StopReason,
    begin_evidence_collection,
    complete_evidence_collection,
    initialize_deterministic_fixture_investigation,
    initialize_session,
    parse_session_state,
    profile_parquet_artifact,
    state_digest,
)


PROJECT_ROOT = Path(__file__).parents[1]


def _service(tmp_path: Path) -> SessionService:
    return SessionService(
        project_root=PROJECT_ROOT,
        sessions_root=tmp_path / "sessions",
    )


def _fixture_state():
    return initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)


def test_service_creates_and_round_trips_typed_session(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = _fixture_state()

    created = service.create(state)
    observed = service.observe(state.authorization.session_id)

    assert created.revision == 1
    assert observed == created
    assert observed.state == state
    assert observed.state.authorization == state.authorization
    assert observed.state_digest == state_digest(state)
    assert service.list_sessions() == (state.authorization.session_id,)
    assert parse_session_state(state.to_dict()) == state


def test_service_rejects_conflicting_session_creation(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = _fixture_state()
    service.create(state)
    conflicting = replace(
        state,
        final_summary="Attempt to redefine the existing session.",
    )

    with pytest.raises(SessionConflictError, match="already exists"):
        service.create(conflicting)


def test_service_rejects_stale_revision_and_preserves_latest_state(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = _fixture_state()
    created = service.create(state)
    first = service.update(
        state,
        expected_revision=created.revision,
        operation="checkpoint",
    )

    with pytest.raises(SessionConflictError, match="Stale revision"):
        service.update(
            state,
            expected_revision=created.revision,
            operation="stale-checkpoint",
        )

    observed = service.observe(state.authorization.session_id)
    assert observed.revision == 2
    assert observed.state_digest == first.state_digest


def test_service_rejects_non_append_only_updates(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = _fixture_state()
    created = service.create(state)
    conflicting = replace(state, finding_ids=state.finding_ids[1:])

    with pytest.raises(SessionConflictError, match="append-only"):
        service.update(
            conflicting,
            expected_revision=created.revision,
            operation="overwrite-evidence",
        )


def test_service_recovers_authoritative_state_from_append_only_events(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = _fixture_state()
    created = service.create(state)
    updated = service.update(
        state,
        expected_revision=created.revision,
        operation="checkpoint",
    )
    snapshot_path = (
        tmp_path / "sessions" / state.authorization.session_id / "session.json"
    )
    snapshot_path.write_text("not valid json", encoding="utf-8")

    recovered = service.observe(state.authorization.session_id)

    assert recovered == updated
    assert json.loads(snapshot_path.read_text(encoding="utf-8")) == updated.to_dict()


def test_service_detects_digest_chain_tampering(tmp_path: Path) -> None:
    service = _service(tmp_path)
    state = _fixture_state()
    created = service.create(state)
    service.update(
        state,
        expected_revision=created.revision,
        operation="checkpoint",
    )
    second_event = (
        tmp_path
        / "sessions"
        / state.authorization.session_id
        / "history"
        / "00000002.json"
    )
    payload = json.loads(second_event.read_text(encoding="utf-8"))
    payload["previous_digest"] = "0" * 64
    second_event.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SessionRevisionError, match="digest chain"):
        service.observe(state.authorization.session_id)


@pytest.mark.parametrize("adapter", (SessionAdapter.DETERMINISTIC, SessionAdapter.LANGGRAPH))
def test_service_runs_and_resumes_both_bounded_adapters(
    tmp_path: Path,
    adapter: SessionAdapter,
) -> None:
    service = _service(tmp_path)
    started = service.start_fixture_session()

    completed = service.run(
        started.state.authorization.session_id,
        adapter=adapter,
        expected_revision=started.revision,
    )
    resumed = service.run(
        started.state.authorization.session_id,
        adapter=adapter,
        expected_revision=completed.revision,
    )

    assert completed.state.phase is InvestigationPhase.STOPPED
    assert len(completed.state.tool_requests) == 2
    assert len(completed.state.tool_results) == 2
    assert completed.revision > 2
    assert resumed == completed


@pytest.mark.parametrize("adapter", (SessionAdapter.DETERMINISTIC, SessionAdapter.LANGGRAPH))
def test_service_recovers_after_crash_without_repeating_completed_check(
    tmp_path: Path,
    adapter: SessionAdapter,
) -> None:
    service = _service(tmp_path)
    started = service.start_fixture_session()

    class CrashAfterOneCheckPlanner:
        def __init__(self) -> None:
            self.calls = 0
            self.delegate = DeterministicInvestigationPlanner()

        def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated process interruption")
            return self.delegate.propose(context)

    with pytest.raises(RuntimeError, match="simulated process interruption"):
        service.run(
            started.state.authorization.session_id,
            adapter=adapter,
            planner=CrashAfterOneCheckPlanner(),
        )

    recovered = service.observe(started.state.authorization.session_id)
    assert recovered.revision == 2
    assert recovered.state.phase is InvestigationPhase.EVALUATE_EVIDENCE
    assert len(recovered.state.tool_requests) == 1
    assert len(recovered.state.tool_results) == 1

    completed = service.run(
        started.state.authorization.session_id,
        adapter=adapter,
    )

    assert completed.state.phase is InvestigationPhase.STOPPED
    assert len(completed.state.tool_requests) == 2
    assert len(completed.state.tool_results) == 2
    assert completed.revision > recovered.revision


def test_service_persists_immutable_human_review_once(tmp_path: Path) -> None:
    service = _service(tmp_path)
    started = service.start_fixture_session()
    completed = service.run(
        started.state.authorization.session_id,
        adapter=SessionAdapter.DETERMINISTIC,
    )
    review = SessionFinalReview(
        session_id=completed.state.authorization.session_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        disposition=HumanDisposition.APPROVE,
        rationale="The bounded fixture result is ready for human acceptance.",
        finding_ids=completed.state.finding_ids[:1],
    )

    reviewed = service.review(review, expected_revision=completed.revision)
    observed = service.observe(review.session_id)

    assert reviewed.review == review
    assert observed == reviewed
    assert reviewed.revision == completed.revision + 1
    assert reviewed.state == completed.state
    assert service.review(review, expected_revision=reviewed.revision) == reviewed

    with pytest.raises(SessionConflictError, match="immutable"):
        service.review(
            replace(review, rationale="A conflicting disposition."),
            expected_revision=reviewed.revision,
        )
    with pytest.raises(SessionConflictError, match="immutable"):
        service.update(
            replace(
                reviewed.state,
                skipped_check_signatures=("check_post_review",),
            ),
            expected_revision=reviewed.revision,
            operation="post-review-state-change",
        )


def test_service_rejects_review_before_stop(tmp_path: Path) -> None:
    service = _service(tmp_path)
    started = service.start_fixture_session()
    review = SessionFinalReview(
        session_id=started.state.authorization.session_id,
        reviewer="fixture-reviewer",
        reviewed_at_utc=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
        disposition=HumanDisposition.DEFER,
        rationale="Too early.",
        finding_ids=started.state.finding_ids[:1],
    )

    with pytest.raises(SessionServiceError, match="requires a stopped session"):
        service.review(review)


def test_service_runs_real_artifact_through_bounded_planner(tmp_path: Path) -> None:
    artifact_id = "ercot_hourly_panel"
    artifact_root = PROJECT_ROOT / "data" / "processed" / artifact_id
    first_file = next(artifact_root.rglob("*.parquet"))
    profile = profile_parquet_artifact(first_file, artifact_id=artifact_id)
    authorization = SessionAuthorization(
        session_id="eda_session_real_artifact_v1",
        question="Are timestamp intervals valid in the first real artifact partition?",
        artifact_ids=(artifact_id,),
        allowed_checks=("inspect_timestamp_gaps",),
        budgets=SessionBudgets(
            max_rounds=2,
            max_tool_calls=2,
            max_runtime_seconds=60,
            max_sample_rows=100_000,
            max_output_bytes=100_000,
        ),
        required_stop_conditions=tuple(StopReason),
        allow_plots=False,
        allow_followup_reports=False,
        known_contract_risks=("One bounded real-artifact partition.",),
    )
    state = initialize_session(authorization)
    state = begin_evidence_collection(state)
    state = complete_evidence_collection(
        state,
        tuple(finding.finding_id for finding in profile.findings),
    )

    class OneCheckPlanner:
        def propose(self, context: InvestigationStateSlice) -> InvestigationAction:
            if context.executed_check_signatures:
                return InvestigationAction(
                    action=InvestigationActionKind.STOP,
                    rationale="The bounded real-artifact check completed.",
                    final_summary="One registered real-artifact investigation completed.",
                )
            return InvestigationAction(
                action=InvestigationActionKind.SELECT_CHECK,
                rationale="Inspect the first authorized real-artifact partition.",
                request=SessionToolRequest(
                    request_id="request_real_timestamp_v1",
                    session_id=context.session_id,
                    check_id="inspect_timestamp_gaps",
                    artifact_id=artifact_id,
                    parameters={"max_gap_hours": 6},
                    finding_ids=context.latest_finding_ids,
                    predicted_runtime_seconds=30,
                    predicted_sample_rows=100_000,
                    predicted_output_bytes=50_000,
                ),
            )

    service = _service(tmp_path)
    started = service.create(state)

    completed = service.run(
        authorization.session_id,
        adapter=SessionAdapter.LANGGRAPH,
        planner=OneCheckPlanner(),
        expected_revision=started.revision,
    )

    assert completed.state.phase is InvestigationPhase.STOPPED
    assert len(completed.state.tool_results) == 1
    assert completed.state.tool_results[0].artifact_id == artifact_id


def test_marimo_reference_app_is_importable() -> None:
    namespace = runpy.run_path(
        str(PROJECT_ROOT / "notebooks" / "02_bounded_agent_session.py")
    )

    assert isinstance(namespace["app"], marimo.App)


def test_snapshot_rejects_unknown_session_path(tmp_path: Path) -> None:
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="path characters"):
        service.observe("../../outside")
