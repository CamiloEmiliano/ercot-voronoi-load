from pathlib import Path

import pytest

from bayes_demand_fcst.mcp_core.project_inspection import (
    ProjectInspectionError,
    load_pipeline_definition,
)


def _write_pipeline(tmp_path: Path, payload: str) -> Path:
    path = tmp_path / "dvc.yaml"
    path.write_text(payload, encoding="utf-8")
    return path


def test_pipeline_definition_builds_exact_downstream_plan(tmp_path: Path) -> None:
    definition = load_pipeline_definition(
        _write_pipeline(
            tmp_path,
            """stages:
  prepare_a:
    deps:
      - data/raw/a
    outs:
      - data/interim/a
  prepare_b:
    deps:
      - data/raw/b
    outs:
      - data/interim/b
  assemble:
    deps:
      - data/interim/a
      - data/interim/b
    outs:
      - data/processed/panel
  publish:
    deps:
      - data/processed/panel
    outs:
      - data/processed/report
""",
        )
    )

    assert tuple(stage.stage_id for stage in definition.stages) == (
        "assemble",
        "prepare_a",
        "prepare_b",
        "publish",
    )
    assert definition.stage_for_path("data/interim/a") == "prepare_a"
    assert definition.affected_stages(stage_id="prepare_a") == ("assemble", "publish")
    assert definition.affected_stages(stage_id="prepare_b") == ("assemble", "publish")
    assert definition.affected_stages(stage_id="publish") == ()


def test_pipeline_definition_rejects_unknown_stage_and_duplicate_output(
    tmp_path: Path,
) -> None:
    definition = load_pipeline_definition(
        _write_pipeline(
            tmp_path,
            """stages:
  prepare:
    outs:
      - data/interim/a
""",
        )
    )

    with pytest.raises(ProjectInspectionError, match="not registered"):
        definition.affected_stages(stage_id="unknown")

    with pytest.raises(ProjectInspectionError, match="one producing stage"):
        load_pipeline_definition(
            _write_pipeline(
                tmp_path,
                """stages:
  first:
    outs:
      - data/shared
  second:
    outs:
      - data/shared
""",
            )
        )


@pytest.mark.parametrize(
    "payload",
    [
        "[]\n",
        "stages: []\n",
        "stages:\n  broken: not-an-object\n",
        "stages:\n  broken:\n    deps: data/raw/input\n",
    ],
)
def test_pipeline_definition_rejects_malformed_authority(
    tmp_path: Path, payload: str
) -> None:
    with pytest.raises(ProjectInspectionError):
        load_pipeline_definition(_write_pipeline(tmp_path, payload))
