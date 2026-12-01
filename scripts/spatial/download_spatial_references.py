"""Download pinned Gate 5 coastline, weather-zone, and ERCOT mapping references."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data/external/spatial_references"
COASTLINE_URL = "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_coastline.zip"
WEATHER_ZONES_URL = (
    "https://services.arcgis.com/l483wZ43iEK8alrh/arcgis/rest/services/"
    "ERCOTpriceeventsstory_weatherzones_supporting_/FeatureServer/0/query"
    "?where=1%3D1&outFields=*&outSR=4326&f=geojson"
)
ERCOT_WORKBOOK_URL = (
    "https://www.ercot.com/files/docs/2024/04/30/"
    "Appendix_D_Profile_Decision_Tree_050124.xlsx"
)
DOWNLOADS = (
    (COASTLINE_URL, "ne_10m_coastline.zip"),
    (WEATHER_ZONES_URL, "ercot_weather_zones_arcgis.geojson"),
    (ERCOT_WORKBOOK_URL, "Appendix_D_Profile_Decision_Tree.xlsx"),
)
DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def download_file(url: str, destination: Path) -> None:
    """Download one source atomically with an explicit research user agent."""
    request = Request(url, headers={"User-Agent": "bayes-demand-fcst spatial downloader"})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(request, timeout=120) as response, NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
            temporary_file.write(chunk)
    temporary_path.replace(destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for url, filename in DOWNLOADS:
        destination = args.output_dir / filename
        if destination.exists() and not args.overwrite:
            print(f"exists: {destination}")
            continue
        if not args.execute:
            print(f"would download: {url} -> {destination}")
            continue
        print(f"downloading: {destination}")
        download_file(url, destination)
        print(f"saved: {destination}")


if __name__ == "__main__":
    main()
