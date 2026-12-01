from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bayes_demand_fcst.weather import WeatherProvenance
from bayes_demand_fcst.weather.conditioned import (
    ALTI_TO_HPA,
    DeltaPressureDrift,
    fit_delta_pressure_drift,
    impute_cloud_fraction,
    impute_visibility,
    reconcile_conditioned_variables,
    reconstruct_mslp,
)
from bayes_demand_fcst.weather.conditioned_store import (
    _fit_delta_pressure_drift_from_artifacts,
    build_weather_station_hourly,
)
from bayes_demand_fcst.weather.contracts import (
    weather_primary_hourly_schema,
    weather_station_hourly_schema,
)


def test_delta_pressure_drift_uses_elevation_and_temperature_interaction() -> None:
    samples = pd.DataFrame(
        {
            "elevation_m": [0.0, 500.0, 1_000.0, 1_500.0],
            "tmpf_12h": [59.0, 69.0, 79.0, 39.0],
            "delta_p": [1.0, 2.0, 4.0, -0.5],
        }
    )

    drift = fit_delta_pressure_drift(samples)

    assert drift.coefficients == pytest.approx((1.0, 0.001, 0.0001))
    assert drift.sample_count == 4
    assert drift.predict(1_000.0, 79.0) == pytest.approx(4.0)


def test_delta_pressure_artifact_fit_reads_monthly_primary_and_clean_inputs(tmp_path: Path) -> None:
    stations = pd.DataFrame(
        {
            "station_id": ["AAA", "BBB", "CCC"],
            "elevation_m": [0.0, 100.0, 200.0],
        }
    )
    clean_dir = tmp_path / "clean"
    clean_path = clean_dir / "state=tx" / "year=2021" / "month=12" / "part.parquet"
    clean_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_id": ["AAA", "BBB", "CCC", "BBB"],
            "observed_at_utc": pd.to_datetime(
                [
                    "2021-12-01T00:55:00Z",
                    "2021-12-01T00:55:00Z",
                    "2021-12-01T00:55:00Z",
                    "2021-12-01T01:55:00Z",
                ],
                utc=True,
            ),
            "delta_p": [1.0, 1.1, 1.6, 0.9],
        }
    ).to_parquet(clean_path, index=False)

    primary_dir = tmp_path / "primary"
    primary_path = primary_dir / "year=2021" / "month=12" / "primary.parquet"
    primary_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_id": ["AAA", "BBB", "CCC", "AAA", "BBB", "CCC"],
            "timestamp_utc": pd.to_datetime(
                [
                    "2021-12-01T01:00:00Z",
                    "2021-12-01T01:00:00Z",
                    "2021-12-01T01:00:00Z",
                    "2021-12-01T02:00:00Z",
                    "2021-12-01T02:00:00Z",
                    "2021-12-01T02:00:00Z",
                ],
                utc=True,
            ),
            "tmpf_12h": [59.0, 59.0, 79.0, 59.0, 39.0, 59.0],
        }
    ).to_parquet(primary_path, index=False)

    drift = _fit_delta_pressure_drift_from_artifacts(
        clean_dir,
        primary_dir,
        stations,
        pd.Timestamp("2021-12-31T23:59:59Z"),
    )

    assert drift.sample_count == 4
    assert drift.coefficients == pytest.approx((1.0, 0.001, 0.0001))


def test_impute_visibility_uses_clear_prior_and_keeps_bounds() -> None:
    all_clear = impute_visibility((10.0, 10.0), (1_000.0, 2_000.0))
    distant_fog = impute_visibility((0.0,), (1_000_000.0,))

    assert all_clear == 10.0
    assert 0.0 <= distant_fog <= 10.0
    assert distant_fog > 9.0

    with pytest.raises(ValueError, match="equal lengths"):
        impute_visibility((8.0,), (1_000.0, 2_000.0))


def test_impute_cloud_fraction_short_circuits_uniform_neighborhood() -> None:
    assert impute_cloud_fraction((0.0, 0.0), (10_000.0, 20_000.0)) == 0.0
    assert impute_cloud_fraction((1.0, 1.0), (10_000.0, 20_000.0)) == 1.0
    mixed = impute_cloud_fraction((0.0, 1.0), (10_000.0, 20_000.0))

    assert 0.0 <= mixed <= 1.0
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        impute_cloud_fraction((1.1,), (10_000.0,))


def test_reconstruct_mslp_propagates_units_provenance_and_variance() -> None:
    frame = pd.DataFrame(
        {
            "alti": [30.0],
            "delta_p": [1.25],
            "alti_provenance": [WeatherProvenance.LOCAL_TEMPORAL],
            "delta_p_provenance": [WeatherProvenance.SPATIOTEMPORAL_KRIG],
            "alti_kriging_variance": [0.01],
            "delta_p_kriging_variance": [0.25],
        }
    )

    result = reconstruct_mslp(frame)

    assert result.loc[0, "mslp"] == pytest.approx(ALTI_TO_HPA * 30.0 + 1.25)
    assert result.loc[0, "mslp_provenance"] == WeatherProvenance.SPATIOTEMPORAL_KRIG
    assert result.loc[0, "mslp_kriging_variance"] == pytest.approx(ALTI_TO_HPA**2 * 0.01 + 0.25)


def test_conditioned_reconciliation_applies_physical_guards_only_to_imputed_rows() -> None:
    frame = pd.DataFrame(
        {
            "alti": [30.0, 30.0],
            "delta_p": [0.0, 0.0],
            "alti_provenance": [WeatherProvenance.EXACT_ON_HOUR] * 2,
            "delta_p_provenance": [WeatherProvenance.LOCAL_TEMPORAL] * 2,
            "vsby": [1.0, 1.0],
            "vsby_provenance": [
                WeatherProvenance.SPATIOTEMPORAL_KRIG,
                WeatherProvenance.EXACT_ON_HOUR,
            ],
            "cloud_frac": [0.2, 0.2],
            "cloud_frac_provenance": [
                WeatherProvenance.SPATIOTEMPORAL_KRIG,
                WeatherProvenance.EXACT_ON_HOUR,
            ],
            "tmpf": [80.0, 80.0],
            "dwpf": [70.0, 70.0],
            "p01i": [0.0, 0.1],
        }
    )

    reconciled, quality = reconcile_conditioned_variables(frame)

    assert reconciled.loc[0, "vsby"] == 10.0
    assert reconciled.loc[1, "vsby"] == 1.0
    assert reconciled.loc[0, "cloud_frac"] == 0.2
    assert reconciled.loc[1, "cloud_frac"] == 0.2
    assert quality["vsby_fog_guard_resets"] == 1
    assert quality["cloud_frac_rain_floor_adjustments"] == 0


def test_conditioned_reconciliation_applies_rain_cloud_floor_to_spatial_row() -> None:
    frame = pd.DataFrame(
        {
            "cloud_frac": [0.2],
            "cloud_frac_provenance": [WeatherProvenance.SPATIOTEMPORAL_KRIG],
            "p01i": [0.05],
        }
    )

    reconciled, quality = reconcile_conditioned_variables(frame)

    assert reconciled.loc[0, "cloud_frac"] == 0.75
    assert quality["cloud_frac_rain_floor_adjustments"] == 1


def _write_conditioned_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    stations_path = tmp_path / "station_metadata.parquet"
    pd.DataFrame(
        {
            "station_id": ["AAA", "BBB"],
            "source_state": ["TX", "TX"],
            "longitude_wgs84": [-100.0, -99.9],
            "latitude_wgs84": [30.0, 30.1],
            "elevation_m": [100.0, 120.0],
            "first_observed_utc": [pd.Timestamp("2024-01-01", tz="UTC")] * 2,
            "last_observed_utc": [pd.Timestamp("2024-01-01", tz="UTC")] * 2,
            "observation_count": [1, 1],
        }
    ).to_parquet(stations_path, index=False)

    clean_dir = tmp_path / "weather_irregular_clean"
    clean_path = clean_dir / "state=tx" / "year=2024" / "month=01" / "part.parquet"
    clean_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "station_id": ["AAA"],
            "observed_at_utc": [pd.Timestamp("2024-01-01T00:55:00Z")],
            "tmpf": [70.0],
            "delta_p": [1.0],
            "vsby": [2.0],
            "cloud_frac": [0.8],
        }
    ).to_parquet(clean_path, index=False)

    primary_dir = tmp_path / "weather_primary_hourly"
    primary_path = primary_dir / "year=2024" / "month=01" / "primary.parquet"
    primary_path.parent.mkdir(parents=True)
    primary_rows: list[dict[str, object]] = []
    for station_id in ("AAA", "BBB"):
        row: dict[str, object] = {
            field.name: np.nan for field in weather_primary_hourly_schema.fields
        }
        row.update(
            {
                "station_id": station_id,
                "timestamp_utc": pd.Timestamp("2024-01-01T01:00:00Z"),
                "tmpf": 70.0,
                "dwpf": 65.0,
                "relh": 80.0,
                "feel": 68.0,
                "feel_diff": -2.0,
                "alti": 30.0,
                "p01i": 0.1 if station_id == "BBB" else 0.0,
                "tmpf_12h": 70.0,
                "p01i_wet_probability": 1.0 if station_id == "BBB" else 0.0,
                "tmpf_provenance": WeatherProvenance.LOCAL_TEMPORAL,
                "dwpf_provenance": WeatherProvenance.LOCAL_TEMPORAL,
                "feel_diff_provenance": WeatherProvenance.LOCAL_TEMPORAL,
                "alti_provenance": WeatherProvenance.LOCAL_TEMPORAL,
                "p01i_provenance": WeatherProvenance.LOCAL_TEMPORAL,
                "tmpf_kriging_variance": 1.0,
                "dwpf_kriging_variance": 1.0,
                "feel_diff_kriging_variance": 1.0,
                "alti_kriging_variance": 0.01,
                "tmpf_12h_complete_count": 12,
            }
        )
        primary_rows.append(row)
    pd.DataFrame(primary_rows, columns=weather_primary_hourly_schema.required_columns).to_parquet(
        primary_path, index=False
    )

    calibration_dir = tmp_path / "weather_calibration"
    calibration_dir.mkdir()
    (calibration_dir / "solver_config.json").write_text(
        json.dumps(
            {
                "train_end_utc": "2021-12-31T23:59:59+00:00",
                "covariance_parameters": {
                    "delta_p": {
                        "kernel": "matern32",
                        "variance": 2.0,
                        "spatial_length_m": 400000.0,
                        "temporal_length_hours": 18.0,
                        "nugget_variance": 0.09,
                    },
                    "cloud_frac": {
                        "kernel": "exponential",
                        "variance": 0.08,
                        "spatial_length_m": 100000.0,
                        "temporal_length_hours": 4.0,
                        "nugget_variance": 0.01,
                    },
                },
                "idw_parameters": {
                    "spatial_length_m": 45000.0,
                    "prior_weight": 0.15,
                    "wet_probability_threshold": 0.5,
                },
            }
        ),
        encoding="utf-8",
    )
    return stations_path, clean_dir, primary_dir, calibration_dir


def test_build_conditioned_cube_aligns_local_and_spatial_station_hours(tmp_path: Path) -> None:
    stations_path, clean_dir, primary_dir, calibration_dir = _write_conditioned_fixture(tmp_path)
    output_dir = tmp_path / "weather_station_hourly"

    report = build_weather_station_hourly(
        clean_dir=clean_dir,
        primary_dir=primary_dir,
        calibration_dir=calibration_dir,
        station_metadata_path=stations_path,
        output_dir=output_dir,
        start_utc=pd.Timestamp("2024-01-01T01:00:00Z"),
        end_utc=pd.Timestamp("2024-01-01T01:00:00Z"),
        delta_pressure_drift=DeltaPressureDrift((0.0, 0.0, 0.0), 3, 1.0),
    )

    result = pd.read_parquet(next(output_dir.rglob("*.parquet"))).sort_values("station_id")
    aaa = result.loc[result["station_id"] == "AAA"].iloc[0]
    bbb = result.loc[result["station_id"] == "BBB"].iloc[0]

    assert result.columns.tolist() == list(weather_station_hourly_schema.required_columns)
    assert len(result) == 2
    assert aaa["mslp"] == pytest.approx(ALTI_TO_HPA * 30.0 + 1.0)
    assert aaa["vsby"] == 2.0
    assert aaa["mslp_provenance"] == WeatherProvenance.LOCAL_TEMPORAL
    assert bbb["mslp_provenance"] == WeatherProvenance.SPATIOTEMPORAL_KRIG
    assert bbb["vsby_provenance"] == WeatherProvenance.SPATIOTEMPORAL_KRIG
    assert bbb["cloud_frac_provenance"] == WeatherProvenance.SPATIOTEMPORAL_KRIG
    assert bbb["cloud_frac"] >= 0.75
    assert report["accepted"] is True
    assert report["methods"]["mslp"]["spatial"] == 1
    assert report["quality"]["non_finite_conditioned_values"] == 0
