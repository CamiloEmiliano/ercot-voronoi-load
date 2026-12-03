"""Build clipped ERCT Voronoi cells and persist compact area weights."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pandas as pd
import numpy as np
from pyproj import Transformer
from scipy.spatial import Voronoi
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform, unary_union

from bayes_demand_fcst.spatial import ERCOT_WEATHER_ZONES, UNIT_SUM_TOLERANCE, WeatherZone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATIONS = PROJECT_ROOT / "data/interim/station_metadata/station_metadata.parquet"
DEFAULT_BOUNDARY = PROJECT_ROOT / "data/interim/ercot_map/ercot_boundary.geojson"
DEFAULT_ZONES = PROJECT_ROOT / "data/interim/spatial_references/ercot_weather_zones.geojson"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/interim/voronoi_weights/voronoi_weights.parquet"
DEFAULT_ZONE_OUTPUT = PROJECT_ROOT / "data/interim/voronoi_weights/voronoi_weights_by_zone.parquet"
TARGET_CRS = "EPSG:3083"
SOURCE_CRS = "EPSG:4326"


def _voronoi_finite_polygons_2d(voronoi: Voronoi, radius: float) -> list[list[int]]:
    """Reconstruct finite 2D Voronoi regions from scipy's infinite regions."""
    if voronoi.points.shape[1] != 2:
        raise ValueError("Voronoi reconstruction requires two-dimensional points")

    center = voronoi.points.mean(axis=0)
    ridge_map: dict[int, list[tuple[int, int, int]]] = {}
    for (point_a, point_b), (vertex_a, vertex_b) in zip(voronoi.ridge_points, voronoi.ridge_vertices):
        ridge_map.setdefault(point_a, []).append((point_b, vertex_a, vertex_b))
        ridge_map.setdefault(point_b, []).append((point_a, vertex_a, vertex_b))

    regions: list[list[int]] = []
    vertices = voronoi.vertices.tolist()
    for point_index, region_index in enumerate(voronoi.point_region):
        region = voronoi.regions[region_index]
        if all(vertex >= 0 for vertex in region):
            region_vertices = [vertices[vertex] for vertex in region]
            region_center = np.mean(region_vertices, axis=0)
            ordered_region = sorted(
                region,
                key=lambda vertex: np.arctan2(
                    vertices[vertex][1] - region_center[1], vertices[vertex][0] - region_center[0]
                ),
            )
            regions.append(ordered_region)
            continue

        new_region = [vertex for vertex in region if vertex >= 0]
        for neighbor_index, vertex_a, vertex_b in ridge_map[point_index]:
            if vertex_b < 0:
                vertex_a, vertex_b = vertex_b, vertex_a
            if vertex_a >= 0:
                continue

            tangent = voronoi.points[neighbor_index] - voronoi.points[point_index]
            tangent /= (tangent**2).sum() ** 0.5
            normal = np.array([-tangent[1], tangent[0]])
            midpoint = voronoi.points[[point_index, neighbor_index]].mean(axis=0)
            direction = 1 if (midpoint - center) @ normal > 0 else -1
            far_point = voronoi.vertices[vertex_b] + direction * radius * normal
            vertices.append(far_point.tolist())
            new_region.append(len(vertices) - 1)

        region_vertices = [vertices[vertex] for vertex in new_region]
        region_center = np.mean(region_vertices, axis=0)
        new_region.sort(key=lambda vertex: np.arctan2(vertices[vertex][1] - region_center[1], vertices[vertex][0] - region_center[0]))
        regions.append(new_region)

    voronoi.vertices = np.asarray(vertices)
    return regions


def _configuration_id(station_ids: list[str]) -> str:
    digest = hashlib.sha256("\n".join(station_ids).encode("utf-8")).hexdigest()
    return f"all-stations-{digest[:16]}"


def _read_boundary(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("crs") not in {None, SOURCE_CRS}:
        raise ValueError(f"Expected boundary CRS {SOURCE_CRS}, found {payload.get('crs')}")
    geometries = [shape(feature["geometry"]) for feature in payload["features"]]
    boundary = unary_union(geometries)
    if boundary.is_empty or not boundary.is_valid:
        raise ValueError("ERCT boundary is empty or invalid")
    return boundary


def _read_weather_zones(path: Path) -> dict[WeatherZone, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("crs") not in {None, SOURCE_CRS}:
        raise ValueError(f"Expected weather-zone CRS {SOURCE_CRS}, found {payload.get('crs')}")
    geometries_by_zone: dict[WeatherZone, list[Any]] = {}
    for feature in payload.get("features", ()):
        raw_zone = (feature.get("properties") or {}).get("weather_zone")
        if raw_zone is None:
            raise ValueError("Weather-zone feature is missing weather_zone")
        zone = WeatherZone.parse(str(raw_zone))
        geometry = shape(feature["geometry"])
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Weather-zone geometry is invalid for {zone.value}")
        geometries_by_zone.setdefault(zone, []).append(geometry)

    expected = set(ERCOT_WEATHER_ZONES)
    missing = sorted(zone.value for zone in expected - set(geometries_by_zone))
    if missing:
        raise ValueError(f"Weather-zone layer is missing canonical weather zones: {', '.join(missing)}")
    unexpected = sorted(zone.value for zone in set(geometries_by_zone) - expected)
    if unexpected:
        raise ValueError(f"Weather-zone layer has unexpected zones: {', '.join(unexpected)}")
    return {zone: unary_union(geometries) for zone, geometries in geometries_by_zone.items()}


def _zone_weight_records(
    stations: pd.DataFrame,
    cell_polygons: list[Any],
    zones: dict[WeatherZone, Any],
    configuration_id: str,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for zone in ERCOT_WEATHER_ZONES:
        zone_geometry = zones[zone]
        zone_area = float(zone_geometry.area)
        if zone_area <= 0.0:
            raise ValueError(f"Weather-zone geometry has zero area for {zone.value}")
        scope_records: list[dict[str, Any]] = []
        for row, cell in zip(stations.itertuples(), cell_polygons, strict=True):
            clipped = cell.intersection(zone_geometry)
            area = float(clipped.area) if not clipped.is_empty else 0.0
            if area <= 0.0:
                continue
            scope_records.append(
                {
                    "configuration_id": configuration_id,
                    "scope": zone.value,
                    "station_id": row.station_id,
                    "station_aliases": row.station_aliases,
                    "cell_area_m2": area,
                    "area_weight": area / zone_area,
                    "cell_intersects_scope": True,
                }
            )
        scope_weights = pd.DataFrame(scope_records)
        if scope_weights.empty:
            raise ValueError(f"No station Voronoi cells intersect weather zone {zone.value}")
        total = float(scope_weights["area_weight"].sum())
        if not abs(total - 1.0) <= UNIT_SUM_TOLERANCE:
            raise ValueError(f"Voronoi weights do not sum to one for {zone.value}: {total}")
        scope_weights["configuration_area_sum_m2"] = zone_area
        records.extend(
            cast(list[dict[str, Any]], scope_weights.to_dict("records"))
        )
    return pd.DataFrame(records)


def build_voronoi_weights(
    stations_path: Path,
    boundary_path: Path,
    output_path: Path,
    *,
    weather_zones_path: Path | None = None,
    zone_output_path: Path | None = None,
) -> pd.DataFrame:
    """Build one global tessellation and clip it to statewide and optional zone scopes."""
    if (weather_zones_path is None) != (zone_output_path is None):
        raise ValueError("weather_zones_path and zone_output_path must be provided together")
    stations = pd.read_parquet(stations_path)
    required = {"station_id", "longitude_wgs84", "latitude_wgs84"}
    missing = sorted(required - set(stations.columns))
    if missing:
        raise ValueError(f"Station metadata is missing columns: {', '.join(missing)}")
    stations = stations.sort_values("station_id", ignore_index=True)
    if stations["station_id"].duplicated().any():
        raise ValueError("Station metadata contains duplicate station IDs")
    if len(stations) < 4:
        raise ValueError("At least four stations are required for a 2D Voronoi diagram")

    boundary_wgs84 = _read_boundary(boundary_path)
    project = Transformer.from_crs(SOURCE_CRS, TARGET_CRS, always_xy=True).transform
    boundary = transform(project, boundary_wgs84)
    zones = (
        {zone: transform(project, geometry) for zone, geometry in _read_weather_zones(weather_zones_path).items()}
        if weather_zones_path is not None
        else None
    )
    points = [
        Point(float(longitude), float(latitude))
        for longitude, latitude in zip(
            stations["longitude_wgs84"].tolist(),
            stations["latitude_wgs84"].tolist(),
            strict=True,
        )
    ]
    projected_points = [transform(project, point) for point in points]
    coordinates = [[point.x, point.y] for point in projected_points]
    coordinate_columns = ["longitude_wgs84", "latitude_wgs84"]
    stations["station_aliases"] = stations["station_id"]
    stations = (
        stations.groupby(coordinate_columns, as_index=False, sort=True)
        .agg(
            station_id=("station_id", "first"),
            station_aliases=("station_aliases", lambda values: ",".join(sorted(values))),
        )
    )
    points = [
        Point(float(longitude), float(latitude))
        for longitude, latitude in zip(
            stations["longitude_wgs84"].tolist(),
            stations["latitude_wgs84"].tolist(),
            strict=True,
        )
    ]
    projected_points = [transform(project, point) for point in points]
    coordinates = [[point.x, point.y] for point in projected_points]
    voronoi = Voronoi(coordinates)
    span = max(boundary.bounds[2] - boundary.bounds[0], boundary.bounds[3] - boundary.bounds[1])
    regions = _voronoi_finite_polygons_2d(voronoi, radius=span * 10)
    cell_polygons = [Polygon(voronoi.vertices[region]) for region in regions]

    configuration_id = _configuration_id(stations["station_id"].astype(str).tolist())
    boundary_area = boundary.area
    records: list[dict[str, Any]] = []
    for row, polygon in zip(stations.itertuples(), cell_polygons, strict=True):
        clipped = polygon.intersection(boundary)
        area = float(clipped.area) if not clipped.is_empty else 0.0
        records.append(
            {
                "configuration_id": configuration_id,
                "station_id": row.station_id,
                "station_aliases": row.station_aliases,
                "cell_area_m2": area,
                "area_weight": area / boundary_area,
                "cell_intersects_erct": bool(area > 0),
            }
        )

    weights = pd.DataFrame(records)
    weights["configuration_area_sum_m2"] = boundary_area
    if not (weights["area_weight"] >= 0).all() or abs(weights["area_weight"].sum() - 1.0) > 1e-9:
        raise ValueError(f"Voronoi area weights do not sum to one: {weights['area_weight'].sum()}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weights.to_parquet(output_path, index=False, engine="pyarrow", compression="zstd")
    if zones is not None and zone_output_path is not None:
        zone_weights = _zone_weight_records(
            stations,
            cell_polygons,
            zones,
            configuration_id,
        )
        zone_output_path.parent.mkdir(parents=True, exist_ok=True)
        zone_weights.to_parquet(zone_output_path, index=False, engine="pyarrow", compression="zstd")
        zone_totals = zone_weights.groupby("scope")["area_weight"].sum().to_dict()
        zone_station_counts = zone_weights.groupby("scope")["station_id"].nunique().to_dict()
        report = {
            "configuration_id": configuration_id,
            "statewide_area_weight_sum": float(weights["area_weight"].sum()),
            "statewide_station_count": int(len(weights)),
            "zone_area_weight_sums": {str(key): float(value) for key, value in zone_totals.items()},
            "zone_station_counts": {str(key): int(value) for key, value in zone_station_counts.items()},
            "zone_weight_rows": int(len(zone_weights)),
            "accepted": all(
                abs(float(value) - 1.0) <= UNIT_SUM_TOLERANCE
                for value in zone_totals.values()
            ),
        }
        (zone_output_path.parent / "quality_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
    return weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, default=DEFAULT_STATIONS)
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--weather-zones", type=Path, default=DEFAULT_ZONES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--zone-output", type=Path, default=DEFAULT_ZONE_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = build_voronoi_weights(
        args.stations,
        args.boundary,
        args.output,
        weather_zones_path=args.weather_zones,
        zone_output_path=args.zone_output,
    )
    print(f"Wrote {len(weights)} station weights to {args.output}; sum={weights['area_weight'].sum():.12f}")


if __name__ == "__main__":
    main()
