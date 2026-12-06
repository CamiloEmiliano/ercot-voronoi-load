from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from bayes_demand_fcst.eda import (
    CheckRequest,
    execute_registered_check,
    list_registered_checks,
)


PROJECT_ROOT = Path(__file__).parents[1]
FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "eda_panel.parquet"
SOURCE_FINDING_ID = "finding_1234567890abcdef"


def test_registered_checks_are_bounded_and_self_describing() -> None:
    checks = list_registered_checks()
    by_id = {check.check_id: check for check in checks}

    assert set(by_id) == {
        "inspect_timestamp_gaps",
        "summarize_load_by_hour",
        "summarize_temperature_bands",
    }
    for check in checks:
        assert check.allowed_artifacts
        assert check.max_rows > 0
        assert check.max_files > 0
        assert check.parameter_contract
        assert check.can_support
        assert check.cannot_support
        catalog = check.to_dict()
        assert catalog["check_id"] == check.check_id
        assert "runner" not in catalog
        assert catalog["parameters"] == list(check.parameter_contract)


def test_execute_timestamp_gap_check_is_read_only_and_deterministic() -> None:
    before = sha256(FIXTURE_PATH.read_bytes()).hexdigest()
    request = CheckRequest(
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 6},
        finding_ids=(SOURCE_FINDING_ID,),
    )

    first = execute_registered_check(request, project_root=PROJECT_ROOT)
    second = execute_registered_check(request, project_root=PROJECT_ROOT)

    assert first == second
    assert first.check_id == request.check_id
    assert first.artifact.artifact_id == request.artifact_id
    assert first.sampling.selected_rows == 48
    assert first.finding.value["gap_count"] == 0
    assert first.finding.value["gaps_over_max"] == []
    assert first.can_support
    assert first.cannot_support
    assert sha256(FIXTURE_PATH.read_bytes()).hexdigest() == before


def test_timestamp_gap_check_reports_gap_intervals(monkeypatch, tmp_path: Path) -> None:
    artifact_path = tmp_path / "gaps.parquet"
    pd.DataFrame(
        {
            "timestamp_utc": [
                "2024-01-01T00:00:00Z",
                "2024-01-01T01:00:00Z",
                "2024-01-01T05:00:00Z",
            ]
        }
    ).to_parquet(artifact_path, index=False)
    monkeypatch.setattr(
        "bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
        {"eda_panel_fixture": "gaps.parquet"},
    )

    result = execute_registered_check(
        CheckRequest(
            check_id="inspect_timestamp_gaps",
            artifact_id="eda_panel_fixture",
            parameters={"max_gap_hours": 3},
            finding_ids=(SOURCE_FINDING_ID,),
        ),
        project_root=tmp_path,
    )

    assert result.finding.value["gap_count"] == 1
    gaps = result.finding.value["gaps"]
    assert isinstance(gaps, list)
    assert gaps
    first_gap = gaps[0]
    assert isinstance(first_gap, dict)
    assert first_gap["gap_hours"] == 4
    assert result.finding.value["gaps_over_max"] == gaps


def test_execute_load_by_hour_check_uses_fixed_load_column() -> None:
    result = execute_registered_check(
        CheckRequest(
            check_id="summarize_load_by_hour",
            artifact_id="eda_panel_fixture",
            parameters={"value_column": "load_mw"},
            finding_ids=(SOURCE_FINDING_ID,),
        ),
        project_root=PROJECT_ROOT,
    )

    assert result.finding.value["value_column"] == "load_mw"
    hourly_summary = result.finding.value["hourly_summary"]
    assert isinstance(hourly_summary, dict)
    assert len(hourly_summary) == 24


def test_execute_temperature_band_check_bounds_sample_and_validates_column() -> None:
    result = execute_registered_check(
        CheckRequest(
            check_id="summarize_temperature_bands",
            artifact_id="eda_panel_fixture",
            parameters={"value_column": "tmpf_regional", "band_width_f": 5},
            finding_ids=(SOURCE_FINDING_ID,),
        ),
        project_root=PROJECT_ROOT,
    )

    assert result.finding.value["value_column"] == "tmpf_regional"
    assert result.finding.value["band_width"] == 5
    assert result.finding.value["finite_count"] == 47
    with pytest.raises(ValueError, match="value_column"):
        execute_registered_check(
            CheckRequest(
                check_id="summarize_temperature_bands",
                artifact_id="eda_panel_fixture",
                parameters={"value_column": "load_mw", "band_width_f": 5},
                finding_ids=(SOURCE_FINDING_ID,),
            ),
            project_root=PROJECT_ROOT,
        )


def test_registry_rejects_unknown_checks_and_unallowed_artifacts() -> None:
    with pytest.raises(ValueError, match="unknown check_id"):
        execute_registered_check(
            CheckRequest(
                check_id="run_arbitrary_python",
                artifact_id="eda_panel_fixture",
                parameters={},
                finding_ids=(SOURCE_FINDING_ID,),
            ),
            project_root=PROJECT_ROOT,
        )

    with pytest.raises(ValueError, match="not allowed"):
        execute_registered_check(
            CheckRequest(
                check_id="summarize_load_by_hour",
                artifact_id="load_hourly",
                parameters={"value_column": "load_mw"},
                finding_ids=(SOURCE_FINDING_ID,),
            ),
            project_root=PROJECT_ROOT,
        )


def test_registry_rejects_unknown_invalid_and_missing_parameters() -> None:
    base = {
        "check_id": "inspect_timestamp_gaps",
        "artifact_id": "eda_panel_fixture",
        "finding_ids": (SOURCE_FINDING_ID,),
    }

    with pytest.raises(ValueError, match="unexpected parameter"):
        execute_registered_check(
            CheckRequest(**base, parameters={"max_gap_hours": 6, "path": "data/anything"}),
            project_root=PROJECT_ROOT,
        )
    with pytest.raises(ValueError, match="missing parameter"):
        execute_registered_check(
            CheckRequest(**base, parameters={}),
            project_root=PROJECT_ROOT,
        )
    with pytest.raises(ValueError, match="integer"):
        execute_registered_check(
            CheckRequest(**base, parameters={"max_gap_hours": 1.5}),
            project_root=PROJECT_ROOT,
        )
    with pytest.raises(ValueError, match="between"):
        execute_registered_check(
            CheckRequest(**base, parameters={"max_gap_hours": 10_000}),
            project_root=PROJECT_ROOT,
        )


def test_registry_rejects_path_escape_even_for_known_artifact(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
        {"eda_panel_fixture": "../outside.parquet"},
    )

    with pytest.raises(ValueError, match="escapes project root"):
        execute_registered_check(
            CheckRequest(
                check_id="inspect_timestamp_gaps",
                artifact_id="eda_panel_fixture",
                parameters={"max_gap_hours": 6},
                finding_ids=(SOURCE_FINDING_ID,),
            ),
            project_root=tmp_path,
        )


@pytest.mark.parametrize("limit_name, limit_value", (("max_files", 0), ("max_rows", 0)))
def test_registry_rejects_non_positive_tighter_limits(
    limit_name: str,
    limit_value: int,
) -> None:
    request = CheckRequest(
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 6},
        finding_ids=(SOURCE_FINDING_ID,),
    )

    with pytest.raises(ValueError, match="must be positive"):
        execute_registered_check(
            request,
            project_root=PROJECT_ROOT,
            **{limit_name: limit_value},
        )


@pytest.mark.parametrize(
    "limit_name, limit_value",
    (("max_files", 13), ("max_rows", 100_001)),
)
def test_registry_rejects_limits_that_expand_registered_capacity(
    limit_name: str,
    limit_value: int,
) -> None:
    request = CheckRequest(
        check_id="inspect_timestamp_gaps",
        artifact_id="eda_panel_fixture",
        parameters={"max_gap_hours": 6},
        finding_ids=(SOURCE_FINDING_ID,),
    )

    with pytest.raises(ValueError, match="cannot exceed"):
        execute_registered_check(
            request,
            project_root=PROJECT_ROOT,
            **{limit_name: limit_value},
        )
