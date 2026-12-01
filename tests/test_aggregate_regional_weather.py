import importlib.util
from pathlib import Path

import pandas as pd
import pytest


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "weather" / "aggregate_regional_weather.py"
SPEC = importlib.util.spec_from_file_location("aggregate_regional_weather", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Unable to import regional aggregator from {SCRIPT_PATH}")
aggregate_regional_weather = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aggregate_regional_weather)


def _weights(scope: str = "ercot") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "configuration_id": ["config-1", "config-1"],
            "scope": [scope, scope],
            "station_id": ["A", "B"],
            "station_aliases": ["A,A_ALIAS", "B"],
            "area_weight": [0.25, 0.75],
        }
    )


def _weather() -> pd.DataFrame:
    rows = []
    for station_id, tmpf, mslp in (("A_ALIAS", 40.0, 30.0), ("B", 60.0, None)):
        rows.append(
            {
                "station_id": station_id,
                "timestamp_utc": "2024-01-01 00:00Z",
                "tmpf": tmpf,
                "dwpf": 30.0,
                "relh": 50.0,
                "feel": tmpf,
                "p01i": 0.0,
                "mslp": mslp,
                "alti": 30.1,
                "vsby": 10.0,
                "cloud_frac": 0.5,
                "mslp_provenance": 2,
                "cloud_frac_provenance": 3,
            }
        )
    rows.append({**rows[0], "timestamp_utc": "2024-01-01 01:00Z", "tmpf": None, "mslp": None})
    rows[-1]["station_id"] = "B"
    return pd.DataFrame(rows)


def test_aggregate_weather_expands_aliases_and_renormalizes_per_variable():
    result, report = aggregate_regional_weather.aggregate_weather_frame(_weather(), _weights())

    first = result.iloc[0]
    assert first["tmpf_regional"] == pytest.approx(55.0)
    assert first["mslp_regional"] == pytest.approx(30.0)
    assert first["tmpf_coverage"] == pytest.approx(1.0)
    assert first["mslp_coverage"] == pytest.approx(0.25)
    assert first["cloud_frac_regional"] == pytest.approx(0.5)
    assert first["cloud_frac_coverage"] == pytest.approx(1.0)
    assert first["active_station_count"] == 2
    assert report["regional_rows_written"] == 2
    assert report["scope"] == "ercot"


def test_aggregate_weather_counts_coincident_aliases_once():
    frame = _weather().iloc[[0]].copy()
    alias = frame.copy()
    alias["station_id"] = "A"
    alias["tmpf"] = 80.0
    frame = pd.concat((frame, alias), ignore_index=True)

    result, _ = aggregate_regional_weather.aggregate_weather_frame(frame, _weights())

    assert result.iloc[0]["tmpf_coverage"] == pytest.approx(0.25)
    assert result.iloc[0]["tmpf_regional"] == pytest.approx(60.0)


def test_aggregate_weather_derives_regional_pressure_tendency():
    base = _weather().iloc[0].to_dict()
    rows = []
    for offset, pressure in enumerate((1000.0, 1001.0, 1002.0, 1004.0)):
        for station_id in ("A_ALIAS", "B"):
            rows.append(
                {
                    **base,
                    "station_id": station_id,
                    "timestamp_utc": pd.Timestamp("2024-01-01T00:00:00Z") + pd.Timedelta(hours=offset),
                    "mslp": pressure,
                }
            )
    result, _ = aggregate_regional_weather.aggregate_weather_frame(pd.DataFrame(rows), _weights())

    assert result["mslp_tendency_3h"].iloc[:3].isna().all()
    assert result["mslp_tendency_3h"].iloc[3] == pytest.approx(4.0)


def test_aggregate_weather_preserves_zero_coverage_as_missing():
    result, report = aggregate_regional_weather.aggregate_weather_frame(_weather(), _weights())

    second = result.iloc[1]
    assert pd.isna(second["tmpf_regional"])
    assert second["weather_coverage"] == pytest.approx(7.0 / 12.0)
    assert report["timestamps_with_zero_weather_coverage"] == 0


def test_aggregate_regional_weather_writes_month_partition(tmp_path):
    weather_dir = tmp_path / "weather" / "year=2024" / "month=01"
    weather_dir.mkdir(parents=True)
    _weather().to_parquet(weather_dir / "part.parquet", index=False)
    weights_path = tmp_path / "weights.parquet"
    _weights().to_parquet(weights_path, index=False)
    output_dir = tmp_path / "regional"

    report = aggregate_regional_weather.aggregate_regional_weather(
        tmp_path / "weather", weights_path, output_dir
    )

    assert report["partitions_processed"] == 1
    assert (output_dir / "year=2024/month=01/regional.parquet").exists()
    assert (output_dir / "quality_report.json").exists()


def test_aggregate_weather_zone_weights_write_scope_partition(tmp_path):
    weather_dir = tmp_path / "weather" / "year=2024" / "month=01"
    weather_dir.mkdir(parents=True)
    weather = _weather()
    outside_zone = {**weather.iloc[0].to_dict(), "station_id": "OUTSIDE"}
    pd.concat((weather, pd.DataFrame([outside_zone])), ignore_index=True).to_parquet(
        weather_dir / "part.parquet",
        index=False,
    )
    weights_path = tmp_path / "zone_weights.parquet"
    pd.concat((_weights("coast"),), ignore_index=True).to_parquet(weights_path, index=False)
    output_dir = tmp_path / "zones"

    report = aggregate_regional_weather.aggregate_zonal_weather(
        tmp_path / "weather", weights_path, output_dir
    )

    assert report["scopes"] == ["coast"]
    assert (output_dir / "scope=coast/year=2024/month=01/zone.parquet").exists()


def test_aggregate_regional_weather_requires_weather_partitions(tmp_path):
    weights_path = tmp_path / "weights.parquet"
    _weights().to_parquet(weights_path, index=False)

    with pytest.raises(FileNotFoundError, match="No weather partitions"):
        aggregate_regional_weather.aggregate_regional_weather(
            tmp_path / "missing", weights_path, tmp_path / "output"
        )
