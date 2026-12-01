from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml


ROOT = Path(__file__).parents[1]


def _load_script(relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_weather_cli_defaults_are_canonical() -> None:
    station = _load_script("scripts/weather/build_weather_station_hourly.py")
    regional = _load_script("scripts/weather/aggregate_regional_weather.py")

    assert station.DEFAULT_OUTPUT == ROOT / "data/interim/weather_station_hourly"
    assert regional.DEFAULT_WEATHER == ROOT / "data/interim/weather_station_hourly"
    assert regional.DEFAULT_OUTPUT == ROOT / "data/interim/weather_regional_hourly"
    assert regional.DEFAULT_ZONE_OUTPUT == ROOT / "data/interim/weather_zone_hourly"


def test_dvc_cutover_has_only_canonical_weather_stages() -> None:
    payload = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    stages = payload["stages"]

    assert "build_weather_station_hourly" in stages
    assert "aggregate_regional_weather" in stages
    assert "build_weather_station_hourly_v0" not in stages
    assert "aggregate_conditioned_weather_v0" not in stages
    assert "normalize_asos_weather" not in stages
    assert "data/interim/weather_station_hourly" in stages["build_weather_station_hourly"]["outs"]
    assert "data/interim/weather_station_hourly" in " ".join(
        stages["aggregate_regional_weather"]["cmd"].split()
    )
    assert "data/interim/weather_regional_hourly" in stages["assemble_observed_panel"]["deps"]
    assert "data/interim/weather_zone_hourly" in stages["assemble_observed_panel"]["deps"]
    assert "--zone-weather data/interim/weather_zone_hourly" in stages["assemble_observed_panel"]["cmd"]
