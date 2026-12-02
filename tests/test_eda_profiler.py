from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bayes_demand_fcst.eda import (
    FindingKind,
    ProfileBundle,
    profile_frame,
    profile_parquet_artifact,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "eda_panel.parquet"


def _find(bundle: ProfileBundle, kind: FindingKind):
    matches = [finding for finding in bundle.findings if finding.kind is kind]
    assert len(matches) == 1
    return matches[0]


def test_profile_parquet_artifact_produces_complete_deterministic_evidence() -> None:
    first = profile_parquet_artifact(FIXTURE_PATH, artifact_id="artifact_eda_fixture")
    second = profile_parquet_artifact(FIXTURE_PATH, artifact_id="artifact_eda_fixture")

    assert first == second
    assert first.artifact.path == str(FIXTURE_PATH)
    assert first.artifact.file_count == 1
    assert first.artifact.row_count == 48
    assert len(first.artifact.sha256 or "") == 64
    assert first.sampling.available_rows == 48
    assert first.sampling.selected_rows == 48
    assert {finding.kind for finding in first.findings} == set(FindingKind)

    schema = _find(first, FindingKind.SCHEMA)
    timestamp = _find(first, FindingKind.TIMESTAMP)
    missingness = _find(first, FindingKind.MISSINGNESS)
    distribution = _find(first, FindingKind.DISTRIBUTION)
    seasonality = _find(first, FindingKind.SEASONALITY)
    correlation = _find(first, FindingKind.CORRELATION)
    provenance = _find(first, FindingKind.PROVENANCE)

    assert schema.value["row_count"] == 48
    assert timestamp.value["duplicate_count"] == 0
    assert timestamp.value["gap_count"] == 0
    assert missingness.value["by_column"]["tmpf_regional"] == pytest.approx(1 / 48)
    assert missingness.value["by_utc_month"]["2024-01"]["columns_with_missing"][
        "tmpf_regional"
    ] == pytest.approx(1 / 48)
    assert distribution.value["columns"]["load_mw"]["count"] == 48
    assert seasonality.value["hourly_load_mean_rows"] == 24
    assert correlation.value["warning"] == "Correlation does not imply causation."
    assert provenance.value["coverage"]["weather_coverage"]["min"] == pytest.approx(0.98)
    assert len({finding.finding_id for finding in first.findings}) == len(first.findings)


def test_profile_frame_is_read_only_and_serializable() -> None:
    frame = pd.read_parquet(FIXTURE_PATH)
    before = frame.copy(deep=True)

    findings = profile_frame(frame, artifact_id="artifact_eda_fixture")
    payload = [finding.to_dict() for finding in findings]

    pd.testing.assert_frame_equal(frame, before)
    assert len(findings) == len(FindingKind)
    assert payload[0]["artifact_id"] == "artifact_eda_fixture"


def test_profile_frame_reports_timestamp_defects_without_mutating_source() -> None:
    frame = pd.DataFrame(
        {
            "timestamp_utc": [
                "2024-01-01T00:00:00Z",
                "2024-01-01T01:00:00Z",
                "2024-01-01T03:00:00Z",
                "2024-01-01T03:00:00Z",
                "not-a-timestamp",
            ],
            "load_mw": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    findings = profile_frame(frame, artifact_id="artifact_bad_timestamps")
    timestamp = next(finding for finding in findings if finding.kind is FindingKind.TIMESTAMP)

    assert timestamp.value["parse_failures"] == 1
    assert timestamp.value["duplicate_count"] == 1
    assert timestamp.value["monotonic"] is False
    assert timestamp.value["gap_count"] == 1
    assert timestamp.value["missing_hour_count"] == 1


def test_profile_frame_handles_non_numeric_dataset() -> None:
    frame = pd.DataFrame({"source_file": ["a.parquet", "b.parquet"]})

    findings = profile_frame(frame, artifact_id="artifact_labels")

    assert {finding.kind for finding in findings} == {
        FindingKind.SCHEMA,
        FindingKind.MISSINGNESS,
        FindingKind.DISTRIBUTION,
        FindingKind.SEASONALITY,
        FindingKind.CORRELATION,
        FindingKind.PROVENANCE,
    }
    distribution = next(f for f in findings if f.kind is FindingKind.DISTRIBUTION)
    assert distribution.value["columns"] == {}
