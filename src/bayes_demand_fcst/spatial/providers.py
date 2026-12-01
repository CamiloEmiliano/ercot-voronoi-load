"""GeoJSON-backed spatial providers for station enrichment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pyproj import Transformer
from shapely.geometry import GeometryCollection, Point, shape
from shapely.ops import transform, unary_union

from bayes_demand_fcst.spatial.contracts import (
    EPSG_METRIC,
    EPSG_WGS84,
    ERCOT_WEATHER_ZONES,
    WeatherZone,
)


def _crs_name(payload: dict[str, Any]) -> str | None:
    crs = payload.get("crs")
    if crs is None or isinstance(crs, str):
        return crs
    if isinstance(crs, dict):
        properties = crs.get("properties")
        if isinstance(properties, dict):
            name = properties.get("name")
            return str(name) if name is not None else None
    return None


def _read_geojson(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("type") != "FeatureCollection":
        raise ValueError(f"Expected GeoJSON FeatureCollection: {path}")
    crs_name = _crs_name(payload)
    if crs_name not in {None, EPSG_WGS84, "urn:ogc:def:crs:OGC:1.3:CRS84"}:
        raise ValueError(
            f"Expected spatial source CRS {EPSG_WGS84}, found {crs_name!r}: {path}"
        )
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError(f"GeoJSON FeatureCollection is empty: {path}")
    return payload


def _feature_geometries(path: Path) -> list[tuple[dict[str, Any], Any]]:
    payload = _read_geojson(path)
    features = payload["features"]
    records: list[tuple[dict[str, Any], Any]] = []
    for feature in features:
        geometry = shape(feature["geometry"])
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"GeoJSON contains an invalid geometry: {path}")
        properties = feature.get("properties") or {}
        records.append((properties, geometry))
    return records


class GeoJsonCoastlineProvider:
    """Metric distance provider backed by a WGS84 coastline FeatureCollection."""

    def __init__(self, path: Path) -> None:
        geometries = [geometry for _, geometry in _feature_geometries(path)]
        if any(geometry.geom_type not in {"LineString", "MultiLineString"} for geometry in geometries):
            raise ValueError(f"Coastline GeoJSON must contain line geometries: {path}")
        self._transform_to_metric = Transformer.from_crs(
            EPSG_WGS84,
            EPSG_METRIC,
            always_xy=True,
        ).transform
        self._coastline_metric = transform(
            self._transform_to_metric,
            GeometryCollection(geometries),
        )
        if self._coastline_metric.is_empty:
            raise ValueError(f"Coastline GeoJSON is empty after transformation: {path}")

    def distance_km(self, longitude_wgs84: float, latitude_wgs84: float) -> float:
        station = transform(
            self._transform_to_metric,
            Point(float(longitude_wgs84), float(latitude_wgs84)),
        )
        return float(station.distance(self._coastline_metric) / 1000.0)


class GeoJsonWeatherZoneAssigner:
    """Point-in-polygon assigner backed by canonical ERCOT weather-zone polygons."""

    ZONE_PROPERTY_NAMES = ("weather_zone", "zone", "weatherZone", "ZONE")

    def __init__(self, path: Path, *, require_complete: bool = True) -> None:
        by_zone: dict[WeatherZone, list[Any]] = {}
        for properties, geometry in _feature_geometries(path):
            raw_zone = next(
                (properties[name] for name in self.ZONE_PROPERTY_NAMES if name in properties),
                None,
            )
            if raw_zone is None:
                raise ValueError(f"Weather-zone feature is missing a zone property: {path}")
            zone = WeatherZone.parse(str(raw_zone))
            if zone is WeatherZone.OUTSIDE_ERCOT:
                continue
            if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
                raise ValueError(f"Weather-zone GeoJSON must contain polygon geometries: {path}")
            by_zone.setdefault(zone, []).append(geometry)

        required = set(ERCOT_WEATHER_ZONES)
        missing = sorted(zone.value for zone in required - set(by_zone))
        if require_complete and missing:
            raise ValueError(
                f"Weather-zone GeoJSON is missing canonical weather zones: {', '.join(missing)}"
            )
        unexpected = sorted(zone.value for zone in set(by_zone) - required)
        if unexpected:
            raise ValueError(
                f"Weather-zone GeoJSON contains unexpected weather zones: {', '.join(unexpected)}"
            )
        self._zones = {
            zone: unary_union(geometries)
            for zone, geometries in by_zone.items()
        }
        for zone, geometry in self._zones.items():
            if geometry.is_empty or not geometry.is_valid:
                raise ValueError(f"Weather-zone geometry is invalid after union for {zone.value}: {path}")

    def assign(self, longitude_wgs84: float, latitude_wgs84: float) -> WeatherZone:
        point = Point(float(longitude_wgs84), float(latitude_wgs84))
        matches = [zone for zone, geometry in self._zones.items() if geometry.covers(point)]
        if not matches:
            return WeatherZone.OUTSIDE_ERCOT
        if len(matches) > 1:
            names = ", ".join(sorted(zone.value for zone in matches))
            raise ValueError(f"Weather-zone polygons overlap at ({longitude_wgs84}, {latitude_wgs84}): {names}")
        return matches[0]
