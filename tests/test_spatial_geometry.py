from __future__ import annotations

import json
from pathlib import Path

import pytest
from shapely.geometry import LineString, mapping, box

from bayes_demand_fcst.spatial import WeatherZone
from bayes_demand_fcst.spatial.providers import GeoJsonCoastlineProvider, GeoJsonWeatherZoneAssigner


def _write_geojson(path: Path, features: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": "EPSG:4326",
                "features": features,
            }
        ),
        encoding="utf-8",
    )


def test_geojson_providers_assign_zone_and_measure_metric_coast_distance(tmp_path: Path) -> None:
    coastline_path = tmp_path / "coastline.geojson"
    zones_path = tmp_path / "zones.geojson"
    _write_geojson(
        coastline_path,
        [
            {
                "type": "Feature",
                "properties": {},
                "geometry": mapping(LineString([(-100.0, 25.0), (-100.0, 35.0)])),
            }
        ],
    )
    _write_geojson(
        zones_path,
        [
            {
                "type": "Feature",
                "properties": {"weather_zone": "COAST"},
                "geometry": mapping(box(-101.0, 29.0, -99.0, 31.0)),
            }
        ],
    )

    coastline = GeoJsonCoastlineProvider(coastline_path)
    zones = GeoJsonWeatherZoneAssigner(zones_path, require_complete=False)

    assert coastline.distance_km(-99.0, 30.0) == pytest.approx(96.3, rel=0.01)
    assert zones.assign(-100.0, 30.0) is WeatherZone.COAST
    assert zones.assign(-105.0, 35.0) is WeatherZone.OUTSIDE_ERCOT


def test_geojson_zone_provider_requires_all_canonical_zones(tmp_path: Path) -> None:
    zones_path = tmp_path / "zones.geojson"
    _write_geojson(
        zones_path,
        [
            {
                "type": "Feature",
                "properties": {"weather_zone": "COAST"},
                "geometry": mapping(box(-101.0, 29.0, -99.0, 31.0)),
            }
        ],
    )

    with pytest.raises(ValueError, match="missing canonical weather zones"):
        GeoJsonWeatherZoneAssigner(zones_path)
