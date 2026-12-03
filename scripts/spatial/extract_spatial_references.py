"""Normalize coastline and ERCOT weather-zone references for Gate 5."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, cast
from zipfile import ZipFile

from openpyxl import load_workbook
import shapefile
from shapely.geometry import box, shape
from shapely.ops import unary_union

from bayes_demand_fcst.spatial import EPSG_WGS84, ERCOT_WEATHER_ZONES, WeatherZone

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COASTLINE_ARCHIVE = PROJECT_ROOT / "data/external/spatial_references/ne_10m_coastline.zip"
DEFAULT_ZONES = PROJECT_ROOT / "data/external/spatial_references/ercot_weather_zones_arcgis.geojson"
DEFAULT_WORKBOOK = PROJECT_ROOT / "data/external/spatial_references/Appendix_D_Profile_Decision_Tree.xlsx"
DEFAULT_BOUNDARY = PROJECT_ROOT / "data/interim/ercot_map/ercot_boundary.geojson"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/interim/spatial_references"
GULF_BOUNDS = (-100.0, 18.0, -80.0, 32.5)
ZONE_HEADER = "Weather Zone Code"
ZONE_WORKSHEET = "ZipToZone"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _read_feature_collection(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("type") != "FeatureCollection":
        raise ValueError(f"Expected GeoJSON FeatureCollection: {path}")
    crs_name = _crs_name(payload)
    if crs_name not in {None, EPSG_WGS84, "urn:ogc:def:crs:OGC:1.3:CRS84"}:
        raise ValueError(f"Expected {EPSG_WGS84} source GeoJSON: {path}")
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError(f"GeoJSON FeatureCollection is empty: {path}")
    return payload, features


def _extract_coastline_archive(archive_path: Path, destination: Path) -> Path:
    with ZipFile(archive_path) as archive:
        members = archive.infolist()
        for member in members:
            target = (destination / member.filename).resolve()
            if destination.resolve() not in target.parents:
                raise ValueError(f"Unsafe coastline archive member: {member.filename}")
        archive.extractall(destination)
    shapefiles = sorted(destination.rglob("*.shp"))
    if len(shapefiles) != 1:
        raise ValueError(f"Expected one coastline shapefile, found {len(shapefiles)}")
    return shapefiles[0]


def _coastline_features(archive_path: Path, work_dir: Path) -> list[dict[str, Any]]:
    source = _extract_coastline_archive(archive_path, work_dir)
    for sidecar in (".shx", ".dbf", ".prj"):
        if not source.with_suffix(sidecar).exists():
            raise FileNotFoundError(f"Missing coastline shapefile component: {sidecar}")
    prj = source.with_suffix(".prj").read_text(encoding="utf-8", errors="ignore")
    if "WGS_1984" not in prj:
        raise ValueError("Natural Earth coastline source CRS is not WGS84")

    clip = box(*GULF_BOUNDS)
    reader = shapefile.Reader(str(source))
    features: list[dict[str, Any]] = []
    for shape_record in reader.iterShapeRecords():
        source_shape = shape_record.shape
        source_record = shape_record.record
        if source_shape is None:
            continue
        geo_interface = cast(Any, source_shape.__geo_interface__)
        geometry = shape(cast(dict[str, Any], geo_interface)).intersection(clip)
        if geometry.is_empty:
            continue
        properties = dict(source_record.as_dict()) if source_record is not None else {}
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": cast(dict[str, Any], geometry.__geo_interface__),
            }
        )
    if not features:
        raise ValueError("Natural Earth coastline has no features inside the Gulf clip")
    return features


def _workbook_zone_codes(path: Path) -> set[str]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    if ZONE_WORKSHEET not in workbook.sheetnames:
        raise ValueError(f"ERCOT workbook is missing worksheet {ZONE_WORKSHEET!r}")
    sheet = workbook[ZONE_WORKSHEET]
    code_column: int | None = None
    for row in sheet.iter_rows(values_only=True):
        values = [str(value).strip() if value is not None else "" for value in row]
        if ZONE_HEADER in values:
            code_column = values.index(ZONE_HEADER)
            break
    if code_column is None:
        raise ValueError(f"ERCOT workbook is missing {ZONE_HEADER!r} header")

    codes: set[str] = set()
    found_header = False
    for row in sheet.iter_rows(values_only=True):
        values = [value for value in row]
        normalized = [str(value).strip() if value is not None else "" for value in values]
        if ZONE_HEADER in normalized:
            found_header = True
            continue
        if not found_header or code_column >= len(values):
            continue
        code = str(values[code_column]).strip().upper() if values[code_column] is not None else ""
        if code:
            codes.add(code)
    return codes


def _zone_features(
    source_path: Path,
    boundary_path: Path,
    workbook_path: Path,
) -> list[dict[str, Any]]:
    _, source_features = _read_feature_collection(source_path)
    _, boundary_features = _read_feature_collection(boundary_path)
    boundary = unary_union([shape(feature["geometry"]) for feature in boundary_features])
    if boundary.is_empty or not boundary.is_valid:
        raise ValueError("ERCOT boundary is empty or invalid")

    by_zone: dict[WeatherZone, list[Any]] = {}
    for feature in source_features:
        properties = feature.get("properties") or {}
        raw_zone = properties.get("weather_zone") or properties.get("zone")
        if raw_zone is None:
            raise ValueError("Weather-zone feature is missing weather_zone")
        zone = WeatherZone.parse(str(raw_zone))
        geometry = shape(feature["geometry"]).intersection(boundary)
        if geometry.is_empty:
            continue
        if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Weather-zone geometry is not polygonal for {zone.value}")
        by_zone.setdefault(zone, []).append(geometry)

    expected = {zone for zone in ERCOT_WEATHER_ZONES}
    missing = sorted(zone.value for zone in expected - set(by_zone))
    if missing:
        raise ValueError(f"Zone polygon source is missing zones: {', '.join(missing)}")
    unexpected = sorted(zone.value for zone in set(by_zone) - expected)
    if unexpected:
        raise ValueError(f"Zone polygon source has unexpected zones: {', '.join(unexpected)}")

    workbook_codes = _workbook_zone_codes(workbook_path)
    expected_codes = {zone.value.upper() for zone in ERCOT_WEATHER_ZONES}
    if workbook_codes != expected_codes:
        raise ValueError(
            "ERCOT workbook zone codes do not match canonical zones: "
            f"missing={sorted(expected_codes - workbook_codes)}, "
            f"unexpected={sorted(workbook_codes - expected_codes)}"
        )

    return [
        {
            "type": "Feature",
            "properties": {"weather_zone": zone.value},
            "geometry": unary_union(by_zone[zone]).__geo_interface__,
        }
        for zone in ERCOT_WEATHER_ZONES
    ]


def _write_feature_collection(path: Path, features: list[dict[str, Any]], name: str) -> None:
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "name": name,
                "crs": EPSG_WGS84,
                "features": features,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def build_spatial_reference_layers(
    coastline_archive: Path,
    weather_zones_path: Path,
    workbook_path: Path,
    boundary_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build validated coastline and weather-zone GeoJSON reference layers."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    try:
        with tempfile.TemporaryDirectory(prefix="spatial-reference-") as workspace:
            coastline_features = _coastline_features(coastline_archive, Path(workspace))
            zone_features = _zone_features(weather_zones_path, boundary_path, workbook_path)
            _write_feature_collection(
                staging / "gulf_coastline.geojson",
                coastline_features,
                "gulf_coastline_wgs84",
            )
            _write_feature_collection(
                staging / "ercot_weather_zones.geojson",
                zone_features,
                "ercot_weather_zones_wgs84",
            )

            report: dict[str, Any] = {
                "accepted": True,
                "crs": EPSG_WGS84,
                "coastline_feature_count": len(coastline_features),
                "zone_count": len(zone_features),
                "zone_codes": [zone.value for zone in ERCOT_WEATHER_ZONES],
                "sources": {
                    "coastline": {"path": str(coastline_archive), "sha256": _sha256(coastline_archive)},
                    "weather_zones": {"path": str(weather_zones_path), "sha256": _sha256(weather_zones_path)},
                    "ercot_zip_to_zone": {"path": str(workbook_path), "sha256": _sha256(workbook_path)},
                    "ercot_boundary": {"path": str(boundary_path), "sha256": _sha256(boundary_path)},
                },
            }
            (staging / "quality_report.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging.rename(output_dir)
        return report
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coastline-archive", type=Path, default=DEFAULT_COASTLINE_ARCHIVE)
    parser.add_argument("--weather-zones", type=Path, default=DEFAULT_ZONES)
    parser.add_argument("--ercot-workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--ercot-boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_spatial_reference_layers(
        args.coastline_archive,
        args.weather_zones,
        args.ercot_workbook,
        args.ercot_boundary,
        args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
