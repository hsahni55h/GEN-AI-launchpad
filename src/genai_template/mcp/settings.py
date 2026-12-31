"""The MCP__* settings: which MCP servers to use, and how to run our own.

MCP (Model Context Protocol) is a standard way for AI apps to share tools.
Like every setting, these come from environment variables or the .env file.
Turn MCP on and list the servers your agents may use as JSON:

    MCP__ENABLED=true
    MCP__CLIENT_SERVERS='[{"name": "filesystem", "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"]}]'

A server already running somewhere else uses "http" instead:

    MCP__CLIENT_SERVERS='[{"name": "my_remote_server", "transport": "http",
        "url": "http://mcp-server:8001/mcp"}]'

If a server needs a secret (for example a GitHub token), put it in the "env"
field of its entry, and keep that line in .env or your secret store, never in
a committed file.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MCPServerConfig(BaseModel):
    """One external MCP server your agents can use (one entry in MCP__CLIENT_SERVERS).

    Attributes:
        name: A short unique name, used in logs.
        transport: How to reach the server.
            "stdio": start it as a child process on this machine and talk to
            it through its input and output (most servers work this way).
            "http": connect to a server that is already running at `url`.
        command: The program to start, e.g. "npx" or "uvx" (stdio only).
        args: Arguments for the program (stdio only).
        env: Extra environment variables for the program, usually its secrets
            (stdio only). Values are passed as written: ${VAR} is not expanded.
        url: Address of the running server, e.g. "http://localhost:8001/mcp"
            (http only).
    """

    name: str = Field(description="Unique identifier for this MCP server connection")
    transport: Literal["stdio", "http"] = Field(
        description="Connection transport: 'stdio' (subprocess) or 'http' (remote)"
    )

    # stdio only
    command: str | None = Field(
        default=None,
        description="Executable to run as the MCP server process (stdio transport only)",
    )
    args: list[str] = Field(
        default_factory=list,
        description="Arguments to pass to the command (stdio transport only)",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Extra environment variables for the server process (stdio transport only). "
        "Use this to hand the server the secrets it needs.",
    )

    # http only
    url: str | None = Field(
        default=None,
        description="HTTP endpoint of a running MCP server (http transport only)",
    )


class MCPSettings(BaseModel):
    """All MCP settings, found at `settings.mcp` (env vars start with MCP__).

    Attributes:
        enabled: Main on/off switch for using external MCP servers. False
            turns them off without deleting the server list (handy in CI).
        client_servers: The external MCP servers your agents can use.
        server_name: The name this app shows when it runs as an MCP server.
        server_transport: How our own MCP server (server.py) talks to clients:
            "stdio" (default, used by Claude Desktop) or "http". "http" has
            no login yet, so it only starts when ENV is "dev" or "test".
        server_host: Address to listen on when server_transport is "http".
        server_port: Port to listen on when server_transport is "http".
        server_user_id: The user our MCP server acts as. It can only read
            this user's conversations, the same rule the REST API uses.
    """

    enabled: bool = Field(
        default=False,
        description="Master switch — set true to enable MCP client and/or server",
    )

    # Using external MCP servers (client side)
    client_servers: list[MCPServerConfig] = Field(
        default_factory=list,
        description="External MCP servers your agents can use as tool providers",
    )

    # Running this app as an MCP server
    server_name: str = Field(
        default="genai-template",
        description="Name this app advertises when acting as an MCP server",
    )
    server_transport: Literal["stdio", "http"] = Field(
        default="stdio",
        description="Transport for the built-in MCP server: 'stdio' for Claude Desktop, "
        "'http' for an HTTP endpoint (no login yet, so dev/test only)",
    )
    server_host: str = Field(
        default="0.0.0.0",
        description="Host to bind when server_transport is 'http'",
    )
    server_port: int = Field(
        default=8001,
        description="Port to bind when server_transport is 'http'",
    )
    server_user_id: str = Field(
        default="mcp-user",
        min_length=1,
        description="User the MCP server acts as; it can only read this user's conversations",
    )
