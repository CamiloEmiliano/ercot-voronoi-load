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
from .registry import RegisteredResource, ResourceIdPolicy, ResourceRegistry
from .service import DirectInspectionService

__all__ = [
    "DirectInspectionService",
    "MAX_RESOURCE_ID_LENGTH",
    "McpError",
    "McpErrorCode",
    "McpResult",
    "McpResultStatus",
    "RegisteredResource",
    "ResourceIdPolicy",
    "ResourceKind",
    "ResourceRegistry",
    "make_mcp_result",
]
