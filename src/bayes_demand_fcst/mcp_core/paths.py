"""Fixed project-root and registered-path boundary for MCP inspection."""

from __future__ import annotations

from pathlib import Path


class PathBoundaryError(ValueError):
    """Raised when a path cannot be safely resolved within the project root."""


class ProjectBoundary:
    """Resolve only relative project paths that remain beneath one fixed root."""

    def __init__(self, project_root: Path) -> None:
        supplied_root = project_root.expanduser()
        if supplied_root.is_symlink():
            raise PathBoundaryError("The project root cannot be a symlink.")
        try:
            resolved_root = supplied_root.resolve(strict=True)
        except FileNotFoundError as error:
            raise PathBoundaryError("The project root does not exist.") from error
        if not resolved_root.is_dir():
            raise PathBoundaryError("The project root must be a directory.")
        self._project_root = resolved_root

    @property
    def project_root(self) -> Path:
        """Return the fixed, resolved project root."""
        return self._project_root

    def resolve_relative(self, relative_path: str | Path) -> Path:
        """Resolve a relative path and reject traversal or symlink escapes."""
        relative = Path(relative_path)
        if relative.is_absolute():
            raise PathBoundaryError("Absolute paths are not accepted.")
        if any(part == ".." for part in relative.parts):
            raise PathBoundaryError("Path traversal is not accepted.")
        if not relative.parts or relative == Path("."):
            return self._project_root
        try:
            resolved = (self._project_root / relative).resolve(strict=False)
            resolved.relative_to(self._project_root)
        except (OSError, RuntimeError, ValueError) as error:
            raise PathBoundaryError("The resolved path escapes the project root.") from error
        return resolved

    def resolve_child(self, parent: Path, child_id: str) -> Path:
        """Resolve one validated child ID beneath an already-safe parent."""
        if not child_id or Path(child_id).name != child_id or child_id in {".", ".."}:
            raise PathBoundaryError("The child ID is not a valid path component.")
        resolved_parent = self.resolve_existing_path(parent)
        return self.resolve_existing_path(resolved_parent / child_id)

    def resolve_existing_path(self, path: Path) -> Path:
        """Validate an absolute or relative path against the fixed project root."""
        candidate = path if path.is_absolute() else self._project_root / path
        try:
            resolved = candidate.resolve(strict=False)
            resolved.relative_to(self._project_root)
        except (OSError, RuntimeError, ValueError) as error:
            raise PathBoundaryError("The resolved path escapes the project root.") from error
        return resolved
