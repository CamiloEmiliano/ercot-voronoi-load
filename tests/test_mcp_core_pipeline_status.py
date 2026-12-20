from pathlib import Path

import pytest

from bayes_demand_fcst.mcp_core.project_inspection import (
    ProjectInspectionError,
    load_pipeline_definition,
    summarize_pipeline_status,
)


def _definition(tmp_path: Path):
    path = tmp_path / "dvc.yaml"
    path.write_text(
        """stages:
  source:
    outs:
      - data/interim/source
  transform:
    deps:
      - data/interim/source
    outs:
      - data/processed/panel
""",
        encoding="utf-8",
    )
    return load_pipeline_definition(path)


def test_pipeline_status_is_compact_and_deterministic(tmp_path: Path) -> None:
    result = summarize_pipeline_status(
        """{
          "transform": [
            {"changed deps": {"data/interim/source": "modified"}},
            {"changed outs": {"data/processed/panel": "deleted"}}
          ]
        }""",
        definition=_definition(tmp_path),
    )

    assert result == {
        "schema_version": 1,
        "total_stage_count": 2,
        "changed_stage_count": 1,
        "unchanged_stage_count": 1,
        "changed_stages": [
            {
                "stage_id": "transform",
                "changed_dependency_count": 1,
                "changed_output_count": 1,
                "changed_dependencies": ["data/interim/source"],
                "changed_outputs": ["data/processed/panel"],
            }
        ],
    }


@pytest.mark.parametrize(
    "output, message",
    [
        ("[]", "must be an object"),
        ('{"unknown": []}', "unknown stage"),
        ('{"source": {}}', "must be a list"),
        ("not-json", "valid JSON"),
    ],
)
def test_pipeline_status_rejects_malformed_dvc_output(
    tmp_path: Path, output: str, message: str
) -> None:
    with pytest.raises(ProjectInspectionError, match=message):
        summarize_pipeline_status(output, definition=_definition(tmp_path))
