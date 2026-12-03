from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import shapefile
from openpyxl import Workbook
from shapely.geometry import LineString, box, mapping

from bayes_demand_fcst.spatial import ERCOT_WEATHER_ZONES
from scripts.spatial.extract_spatial_references import build_spatial_reference_layers


def _write_coastline_zip(path: Path, tmp_path: Path) -> None:
    source = tmp_path / "ne_10m_coastline.shp"
    with cast(Any, shapefile.Writer(str(source), shapeType=shapefile.POLYLINE)) as writer:
        writer.field("featurecla", "C")
        writer.line([[[-100.0, 20.0], [-100.0, 35.0]]])
        writer.record("Coastline")
    source.with_suffix(".prj").write_text(
        'GEOGCS["GCS_WGS_1984",DATUM["WGS_1984"]]',
        encoding="utf-8",
    )
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for sidecar in (".shp", ".shx", ".dbf", ".prj"):
            archive.write(source.with_suffix(sidecar), source.with_suffix(sidecar).name)


def _write_zones(path: Path) -> None:
    features = []
    for position, zone in enumerate(ERCOT_WEATHER_ZONES):
        left = -104.0 + position * 1.0
        features.append(
            {
                "type": "Feature",
                "properties": {"weather_zone": zone.value.upper()},
                "geometry": mapping(box(left, 29.0, left + 0.9, 31.0)),
            }
        )
    path.write_text(
        json.dumps(
            {"type": "FeatureCollection", "crs": "EPSG:4326", "features": features}
        ),
        encoding="utf-8",
    )


def _write_workbook(path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "ZipToZone"
    for row in range(1, 5):
        sheet.append((None,) * 5)
    sheet.append((None, "Count", "Svc. Address ZIP Code", "Weather Zone Name", "Weather Zone Code"))
    for count, zone in enumerate(ERCOT_WEATHER_ZONES, start=1):
        sheet.append((None, count, 70000 + count, zone.value, zone.value.upper()))
    workbook.save(path)


def test_build_spatial_reference_layers_normalizes_and_validates_sources(tmp_path: Path) -> None:
    coastline_zip = tmp_path / "ne_10m_coastline.zip"
    _write_coastline_zip(coastline_zip, tmp_path)
    zones_geojson = tmp_path / "weather_zones.geojson"
    _write_zones(zones_geojson)
    workbook = tmp_path / "Appendix_D.xlsx"
    _write_workbook(workbook)
    boundary_path = tmp_path / "ercot_boundary.geojson"
    boundary_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": "EPSG:4326",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": mapping(box(-105.0, 28.0, -95.0, 32.0)),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "references"

    report = build_spatial_reference_layers(
        coastline_zip,
        zones_geojson,
        workbook,
        boundary_path,
        output_dir,
    )

    coastline = json.loads((output_dir / "gulf_coastline.geojson").read_text(encoding="utf-8"))
    zones = json.loads((output_dir / "ercot_weather_zones.geojson").read_text(encoding="utf-8"))
    quality = json.loads((output_dir / "quality_report.json").read_text(encoding="utf-8"))

    assert coastline["crs"] == "EPSG:4326"
    assert coastline["features"]
    assert {feature["properties"]["weather_zone"] for feature in zones["features"]} == {
        zone.value for zone in ERCOT_WEATHER_ZONES
    }
    assert report["accepted"] is True
    assert quality["zone_count"] == 8
