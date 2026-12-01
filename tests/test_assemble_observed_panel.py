import importlib.util
from pathlib import Path

import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "panel" / "assemble_observed_panel.py"
SPEC = importlib.util.spec_from_file_location("assemble_observed_panel", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to import panel assembler from {SCRIPT_PATH}")
assemble_observed_panel = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(assemble_observed_panel)


def _load():
    return pd.DataFrame(
        {
            "timestamp_utc": ["2024-01-01 00:00Z", "2024-01-01 01:00Z"],
            "load_mw": [100.0, 110.0],
            "source_file": ["load.parquet", "load.parquet"],
        }
    )


def _weather():
    return pd.DataFrame(
        {
            "timestamp_utc": ["2024-01-01 00:00Z", "2024-01-01 01:00Z"],
            "tmpf_regional": [50.0, 51.0],
            "weather_coverage": [1.0, 0.9],
        }
    )


def _zone_weather():
    scopes = ("coast", "east", "fwest", "north", "ncent", "south", "scent", "west")
    rows = []
    for hour in ("2024-01-01 00:00Z", "2024-01-01 01:00Z"):
        for position, scope in enumerate(scopes):
            rows.append(
                {
                    "timestamp_utc": hour,
                    "tmpf_regional": 50.0 + position,
                    "tmpf_coverage": 1.0,
                    "scope": scope,
                }
            )
    return pd.DataFrame(rows)


def test_assemble_panel_joins_one_to_one_and_normalizes_utc():
    panel, report = assemble_observed_panel.assemble_panel(_load(), _weather())

    assert len(panel) == 2
    assert panel["timestamp_utc"].dt.tz is not None
    assert str(panel["timestamp_utc"].dt.tz) == "UTC"
    assert report["panel_rows"] == 2
    assert panel["load_mw"].tolist() == [100.0, 110.0]


def test_assemble_panel_joins_all_weather_zones():
    panel, report = assemble_observed_panel.assemble_panel(
        _load(), _weather(), zone_weather=_zone_weather()
    )

    assert len(panel) == 2
    assert panel["tmpf_coast"].tolist() == [50.0, 50.0]
    assert panel["tmpf_west"].tolist() == [57.0, 57.0]
    assert panel["tmpf_coverage_ncent"].tolist() == [1.0, 1.0]
    assert report["zone_weather_rows"] == 16
    assert report["zone_weather_hours"] == 2


def test_assemble_panel_requires_all_weather_zones_at_every_hour():
    zone_weather = _zone_weather()
    incomplete = zone_weather[~((zone_weather["timestamp_utc"].str.endswith("00:00Z")) & (zone_weather["scope"] == "west"))]

    with pytest.raises(ValueError, match="all eight weather zones"):
        assemble_observed_panel.assemble_panel(
            _load(), _weather(), zone_weather=incomplete
        )


def test_assemble_panel_rejects_noncanonical_load():
    load = _load().rename(columns={"load_mw": "interval_value_kwh_source"})

    with pytest.raises(ValueError, match="resolve Phase 3"):
        assemble_observed_panel.assemble_panel(load, _weather())


def test_assemble_panel_rejects_duplicate_weather_timestamps():
    weather = pd.concat([_weather(), _weather().iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="weather contains duplicate"):
        assemble_observed_panel.assemble_panel(_load(), weather)


def test_assemble_observed_panel_writes_month_partition(tmp_path):
    load_dir = tmp_path / "load"
    weather_dir = tmp_path / "weather"
    load_dir.mkdir()
    weather_dir.mkdir()
    _load().to_parquet(load_dir / "load.parquet", index=False)
    _weather().to_parquet(weather_dir / "weather.parquet", index=False)
    output_dir = tmp_path / "panel"

    report = assemble_observed_panel.assemble_observed_panel(load_dir, weather_dir, output_dir)

    assert report["panel_rows"] == 2
    assert (output_dir / "year=2024/month=01/panel.parquet").exists()
    assert (output_dir / "quality_report.json").exists()


def test_assemble_observed_panel_persists_zonal_weather(tmp_path):
    load_dir = tmp_path / "load"
    weather_dir = tmp_path / "weather"
    zone_weather_dir = tmp_path / "zone_weather"
    load_dir.mkdir()
    weather_dir.mkdir()
    zone_weather_dir.mkdir()
    _load().to_parquet(load_dir / "load.parquet", index=False)
    _weather().to_parquet(weather_dir / "weather.parquet", index=False)
    _zone_weather().to_parquet(zone_weather_dir / "zone_weather.parquet", index=False)
    output_dir = tmp_path / "panel"

    report = assemble_observed_panel.assemble_observed_panel(
        load_dir,
        weather_dir,
        output_dir,
        zone_weather_dir=zone_weather_dir,
    )
    persisted = pd.read_parquet(output_dir / "year=2024/month=01/panel.parquet")

    assert report["panel_rows_with_zone_weather"] == 2
    assert {"tmpf_coast", "tmpf_west", "tmpf_coverage_ncent"} <= set(persisted.columns)


def test_assemble_observed_panel_requires_both_inputs(tmp_path):
    with pytest.raises(FileNotFoundError, match="No canonical load"):
        assemble_observed_panel.assemble_observed_panel(
            tmp_path / "missing", tmp_path / "weather", tmp_path / "output"
        )

def test_assemble_panel_joins_optional_hourly_fuel_mix():
    fuel_mix = pd.DataFrame(
        {
            "timestamp_utc": [
                "2024-01-01 00:00Z",
                "2024-01-01 00:00Z",
                "2024-01-01 01:00Z",
                "2024-01-01 01:00Z",
            ],
            "fuel_type": ["Coal", "Gas-CC", "Coal", "Gas-CC"],
            "generation_mwh": [40.0, 62.0, 45.0, 66.0],
            "observed_intervals": [4, 4, 3, 4],
        }
    )

    panel, report = assemble_observed_panel.assemble_panel(_load(), _weather(), fuel_mix=fuel_mix)
    assert panel["fuel_coal_mwh"].tolist() == [40.0, 45.0]
    assert panel["fuel_gas_cc_mwh"].tolist() == [62.0, 66.0]
    assert panel.loc[0, "fuel_total_mwh"] == pytest.approx(102.0)
    assert pd.isna(panel.loc[1, "fuel_total_mwh"])
    assert report["fuel_mix_hours"] == 2
    assert report["panel_rows_with_fuel_total"] == 1