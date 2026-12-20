from bayes_demand_fcst.eda.checks import ALLOWED_ARTIFACT_PATHS, list_registered_checks
from bayes_demand_fcst.mcp_core.contracts import ResourceKind
from bayes_demand_fcst.mcp_core.registry import ResourceRegistry


def test_registry_tracks_existing_artifact_and_check_authorities() -> None:
    registry = ResourceRegistry()

    assert registry.list_ids(ResourceKind.ARTIFACT) == tuple(sorted(ALLOWED_ARTIFACT_PATHS))
    assert registry.list_ids(ResourceKind.CHECK) == tuple(
        sorted(check.check_id for check in list_registered_checks())
    )

    artifact = registry.get(ResourceKind.ARTIFACT, "eda_panel_fixture")
    assert artifact is not None
    assert artifact.to_dict() == {
        "resource_kind": "artifact",
        "resource_id": "eda_panel_fixture",
        "authority": "bayes_demand_fcst.eda.checks.ALLOWED_ARTIFACT_PATHS",
        "value": {
            "relative_path": "tests/fixtures/eda_panel.parquet",
            "allowed_checks": [
                "inspect_timestamp_gaps",
                "summarize_load_by_hour",
                "summarize_temperature_bands",
            ],
        },
    }

    check = registry.get(ResourceKind.CHECK, "inspect_timestamp_gaps")
    direct = next(
        registered
        for registered in list_registered_checks()
        if registered.check_id == "inspect_timestamp_gaps"
    )
    assert check is not None
    assert check.value == direct.to_dict()


def test_registry_serializes_only_explicit_versioned_contracts() -> None:
    registry = ResourceRegistry()

    assert registry.list_ids(ResourceKind.CONTRACT) == (
        "weather_calibration_harmonic_v1",
        "weather_irregular_clean_v1",
        "weather_primary_hourly_v1",
        "weather_station_hourly_v1",
    )
    contract = registry.get(ResourceKind.CONTRACT, "weather_station_hourly_v1")
    assert contract is not None
    assert contract.value["schema_name"] == "weather_station_hourly"
    assert contract.value["version"] == 1
    assert contract.value["primary_key"] == ["station_id", "timestamp_utc"]
    fields = contract.value["fields"]
    assert isinstance(fields, list)
    assert len(fields) == 26
    assert registry.get(ResourceKind.CONTRACT, "load_profile") is None


def test_registry_validates_dynamic_report_and_session_ids() -> None:
    registry = ResourceRegistry()

    assert registry.list_ids(ResourceKind.REPORT) == ()
    assert registry.accepts(ResourceKind.REPORT, "eda_0123456789abcdef")
    assert not registry.accepts(ResourceKind.REPORT, "eda_not_a_digest")
    assert not registry.accepts(ResourceKind.REPORT, "../eda_0123456789abcdef")

    assert registry.list_ids(ResourceKind.SESSION) == ()
    assert registry.accepts(ResourceKind.SESSION, "eda_session_fixture_v1")
    assert not registry.accepts(ResourceKind.SESSION, "../../outside")
    assert not registry.accepts(ResourceKind.CHECK, "run_arbitrary_python")
    assert not registry.accepts(ResourceKind.ARTIFACT, "x" * 129)
