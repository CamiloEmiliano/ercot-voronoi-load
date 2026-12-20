"""Local MCP transport adapter for read-only project services."""

from .server import SERVER_NAME, SERVER_TITLE, SERVER_VERSION, create_server, main

__all__ = [
    "SERVER_NAME",
    "SERVER_TITLE",
    "SERVER_VERSION",
    "create_server",
    "main",
]
