"""Fixed read-only DVC inspection with bounded process resources."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time
from typing import Final

from .paths import ProjectBoundary

DEFAULT_TIMEOUT_SECONDS: Final = 15.0
DEFAULT_MAX_OUTPUT_BYTES: Final = 1_048_576
_READ_CHUNK_BYTES: Final = 65_536


class DvcInspection(StrEnum):
    """Fixed DVC inspections available to the MCP service layer."""

    PIPELINE_STATUS = "pipeline_status"
    PIPELINE_DAG = "pipeline_dag"


_COMMAND_ARGUMENTS: dict[DvcInspection, tuple[str, ...]] = {
    DvcInspection.PIPELINE_STATUS: ("status", "--json", "--no-updates"),
    DvcInspection.PIPELINE_DAG: ("dag", "--mermaid"),
}


class DvcInspectionError(RuntimeError):
    """Base class for bounded read-only DVC inspection failures."""


class DvcUnavailableError(DvcInspectionError):
    """Raised when the fixed DVC executable is unavailable."""


class DvcTimeoutError(DvcInspectionError):
    """Raised when a read-only DVC inspection exceeds its deadline."""


class DvcOutputLimitError(DvcInspectionError):
    """Raised when a read-only DVC inspection exceeds its output cap."""


class DvcCommandError(DvcInspectionError):
    """Raised when an allowlisted DVC inspection exits unsuccessfully."""


@dataclass(frozen=True, slots=True)
class DvcInspectionResult:
    """Bounded output from one fixed DVC inspection."""

    inspection: DvcInspection
    exit_code: int
    output: str
    output_bytes: int


class ReadOnlyDvcInspector:
    """Execute only the fixed read-only DVC command set."""

    def __init__(
        self,
        *,
        boundary: ProjectBoundary,
        executable: Path | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_output_bytes < 1:
            raise ValueError("max_output_bytes must be positive")
        self._boundary = boundary
        self._executable = boundary.resolve_existing_path(
            executable if executable is not None else boundary.project_root / ".venv" / "bin" / "dvc"
        )
        self._timeout_seconds = timeout_seconds
        self._max_output_bytes = max_output_bytes

    @property
    def executable(self) -> Path:
        """Return the fixed executable path."""
        return self._executable

    def inspect(self, inspection: DvcInspection) -> DvcInspectionResult:
        """Run one enum-selected read-only DVC inspection with fixed arguments."""
        if not isinstance(inspection, DvcInspection):
            raise TypeError("inspection must be a DvcInspection value")
        if not self._executable.is_file():
            raise DvcUnavailableError("The fixed DVC executable is unavailable.")
        if not os.access(self._executable, os.X_OK):
            raise DvcUnavailableError("The fixed DVC executable is not executable.")

        arguments = (str(self._executable), *_COMMAND_ARGUMENTS[inspection])
        try:
            process = subprocess.Popen(
                arguments,
                cwd=self._boundary.project_root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                shell=False,
                start_new_session=True,
            )
        except (FileNotFoundError, PermissionError, OSError) as error:
            raise DvcUnavailableError("The fixed DVC executable is unavailable.") from error

        output = self._read_bounded_output(process)
        return_code = process.wait(timeout=max(self._timeout_seconds, 0.1))
        if return_code != 0:
            raise DvcCommandError(
                f"The read-only DVC inspection failed with exit code {return_code}."
            )
        return DvcInspectionResult(
            inspection=inspection,
            exit_code=return_code,
            output=output.decode("utf-8", errors="replace"),
            output_bytes=len(output),
        )

    def _read_bounded_output(self, process: subprocess.Popen[bytes]) -> bytes:
        stdout = process.stdout
        if stdout is None:
            _terminate_process(process)
            raise DvcInspectionError("The DVC process did not expose bounded output.")

        captured = bytearray()
        deadline = time.monotonic() + self._timeout_seconds
        selector = selectors.DefaultSelector()
        try:
            selector.register(stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _terminate_process(process)
                    raise DvcTimeoutError("The read-only DVC inspection timed out.")
                events = selector.select(timeout=min(remaining, 0.1))
                if not events:
                    continue
                chunk = os.read(stdout.fileno(), _READ_CHUNK_BYTES)
                if not chunk:
                    break
                captured.extend(chunk)
                if len(captured) > self._max_output_bytes:
                    _terminate_process(process)
                    raise DvcOutputLimitError(
                        "The read-only DVC inspection exceeded its output limit."
                    )
        finally:
            selector.close()
            stdout.close()
        return bytes(captured)


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=0.25)
