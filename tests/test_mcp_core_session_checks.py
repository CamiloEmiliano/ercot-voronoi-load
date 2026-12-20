import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from bayes_demand_fcst.eda.investigation_adapter import (
    initialize_deterministic_fixture_investigation,
)
from bayes_demand_fcst.eda.session_service import SessionService
from bayes_demand_fcst.eda.session_contracts import SessionToolStatus
from bayes_demand_fcst.mcp_core.session_checks import (
    SessionCheckAuthorizationError,
    SessionCheckBudgetError,
    SessionCheckRequestError,
    SessionCheckStateError,
    build_session_check_request,
    compact_session_check_view,
)

PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"


def _service_and_snapshot(tmp_path: Path):
    project = tmp_path / "project"
    fixture = project / "tests" / "fixtures" / "eda_panel.parquet"
    fixture.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURE_PATH, fixture)
    service = SessionService(project_root=project, sessions_root=project / "sessions")
    state = initialize_deterministic_fixture_investigation(project_root=PROJECT_ROOT)
    return service, service.create(state)


def test_request_uses_only_persisted_authorization_and_remaining_budgets(
    tmp_path: Path,
) -> None:
    _, snapshot = _service_and_snapshot(tmp_path)

    request = build_session_check_request(
        snapshot,
        expected_revision=snapshot.revision,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
    )

    assert request.request_id.startswith("mcp_")
    assert request.session_id == snapshot.state.authorization.session_id
    assert request.finding_ids == snapshot.state.finding_ids
    assert request.predicted_sample_rows == 144
    assert request.predicted_runtime_seconds == 30
    assert request.predicted_output_bytes == 30_000


def test_request_rejects_wrong_revision_and_non_select_phase(tmp_path: Path) -> None:
    service, snapshot = _service_and_snapshot(tmp_path)

    with pytest.raises(SessionCheckStateError, match="stale"):
        build_session_check_request(
            snapshot,
            expected_revision=snapshot.revision + 1,
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"max_gap_hours": 2},
        )

    request = build_session_check_request(
        snapshot,
        expected_revision=snapshot.revision,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
    )
    completed = service.run_registered_readonly_check(
        request, expected_revision=snapshot.revision
    )
    with pytest.raises(SessionCheckStateError, match="not ready"):
        build_session_check_request(
            completed,
            expected_revision=completed.revision,
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"max_gap_hours": 2},
        )


def test_request_rejects_authorization_budget_and_parameter_expansion(
    tmp_path: Path,
) -> None:
    _, snapshot = _service_and_snapshot(tmp_path)

    with pytest.raises(SessionCheckAuthorizationError, match="check"):
        build_session_check_request(
            snapshot,
            expected_revision=snapshot.revision,
            check_id="summarize_temperature_bands",
            artifact_id="eda_panel_fixture",
            parameters={"value_column": "tmpf_regional", "band_width_f": 5},
        )
    with pytest.raises(SessionCheckAuthorizationError, match="artifact"):
        build_session_check_request(
            snapshot,
            expected_revision=snapshot.revision,
            check_id="inspect_timestamp_gaps",
            artifact_id="load_hourly",
            parameters={"max_gap_hours": 2},
        )
    with pytest.raises(SessionCheckRequestError, match="invalid"):
        build_session_check_request(
            snapshot,
            expected_revision=snapshot.revision,
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"path": "../../outside"},
        )

    exhausted = replace(
        snapshot.state,
        budget_usage=snapshot.state.budget_usage.__class__(
            rounds=3,
            tool_calls=3,
            runtime_seconds=30,
            sample_rows=144,
            output_bytes=30_000,
        ),
    )
    with pytest.raises(SessionCheckBudgetError, match="remaining"):
        build_session_check_request(
            snapshot.__class__(
                state=exhausted,
                revision=snapshot.revision,
                state_digest=snapshot.state_digest,
            ),
            expected_revision=snapshot.revision,
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"max_gap_hours": 2},
        )


def test_compact_result_redacts_local_sampling_paths(tmp_path: Path) -> None:
    service, snapshot = _service_and_snapshot(tmp_path)
    request = build_session_check_request(
        snapshot,
        expected_revision=snapshot.revision,
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 2},
    )
    completed = service.run_registered_readonly_check(
        request, expected_revision=snapshot.revision
    )

    view = compact_session_check_view(completed)

    assert view.status is SessionToolStatus.OK
    assert view.value["tool_result"]["finding_ids"]
    assert "selected_files" not in view.value["tool_result"]["sampling"]
    assert view.value["tool_result"]["sampling"]["selected_file_count"] == 1
    assert view.evidence[0]["finding_id"] == view.value["tool_result"]["finding_ids"][0]
