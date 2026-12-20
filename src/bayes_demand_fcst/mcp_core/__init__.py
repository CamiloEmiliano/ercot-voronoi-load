"""Transport-free contracts and services for ADR-00012 MCP integration."""

from .contracts import (
    MAX_RESOURCE_ID_LENGTH,
    McpError,
    McpErrorCode,
    McpResult,
    McpResultStatus,
    ResourceKind,
    make_mcp_result,
)
from .dvc_readonly import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    DvcCommandError,
    DvcInspection,
    DvcInspectionError,
    DvcInspectionResult,
    DvcOutputLimitError,
    DvcTimeoutError,
    DvcUnavailableError,
    ReadOnlyDvcInspector,
)
from .paths import PathBoundaryError, ProjectBoundary
from .registry import RegisteredResource, ResourceIdPolicy, ResourceRegistry
from .service import DirectInspectionService

__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "DirectInspectionService",
    "DvcCommandError",
    "DvcInspection",
    "DvcInspectionError",
    "DvcInspectionResult",
    "DvcOutputLimitError",
    "DvcTimeoutError",
    "DvcUnavailableError",
    "MAX_RESOURCE_ID_LENGTH",
    "McpError",
    "McpErrorCode",
    "McpResult",
    "McpResultStatus",
    "PathBoundaryError",
    "ProjectBoundary",
    "ReadOnlyDvcInspector",
    "RegisteredResource",
    "ResourceIdPolicy",
    "ResourceKind",
    "ResourceRegistry",
    "make_mcp_result",
]
