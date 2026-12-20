from pathlib import Path

import pytest

from bayes_demand_fcst.mcp_core.paths import PathBoundaryError, ProjectBoundary


def test_project_boundary_resolves_registered_relative_paths(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    artifact = project / "tests" / "fixtures" / "eda_panel.parquet"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"fixture")

    boundary = ProjectBoundary(project)

    assert boundary.resolve_relative("tests/fixtures/eda_panel.parquet") == artifact
    assert boundary.project_root == project


def test_project_boundary_rejects_symlink_root(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    project_link = tmp_path / "project-link"
    project_link.symlink_to(project, target_is_directory=True)

    with pytest.raises(PathBoundaryError, match="cannot be a symlink"):
        ProjectBoundary(project_link)


@pytest.mark.parametrize("relative", ["../outside", "a/../../outside", "/outside"])
def test_project_boundary_rejects_path_traversal_and_absolute_paths(
    tmp_path: Path, relative: str
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    boundary = ProjectBoundary(project)

    with pytest.raises(PathBoundaryError):
        boundary.resolve_relative(relative)


def test_project_boundary_rejects_symlink_escape(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / "external").symlink_to(outside, target_is_directory=True)
    boundary = ProjectBoundary(project)

    with pytest.raises(PathBoundaryError, match="escapes"):
        boundary.resolve_relative("external/report.json")


def test_project_boundary_allows_internal_symlink_but_not_child_escape(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    reports = project / "reports" / "eda"
    reports.mkdir(parents=True)
    alias = reports / "internal-alias"
    alias.symlink_to(reports / "target", target_is_directory=True)
    target = reports / "target"
    target.mkdir()
    boundary = ProjectBoundary(project)

    assert boundary.resolve_child(reports, "internal-alias") == target

    outside = tmp_path / "outside"
    outside.mkdir()
    escape = reports / "escape"
    escape.symlink_to(outside, target_is_directory=True)
    with pytest.raises(PathBoundaryError, match="escapes"):
        boundary.resolve_child(reports, "escape")


def test_project_boundary_rejects_invalid_child_ids(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    boundary = ProjectBoundary(project)

    for child_id in ("", ".", "..", "nested/report"):
        with pytest.raises(PathBoundaryError, match="child ID"):
            boundary.resolve_child(project, child_id)
