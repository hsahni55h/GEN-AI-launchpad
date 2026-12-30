"""MCP configuration models.

These models live here (separate from the main settings.py) so the MCP
package can be understood and modified in isolation.

───────────────────────────────────────────────────────────────────────────────
HOW TO ADD A NEW MCP SERVER YOUR AGENTS CAN USE
───────────────────────────────────────────────────────────────────────────────
MCP settings come from environment variables (or the .env file), like every
other setting. Turn MCP on and list the servers as JSON in MCP__CLIENT_SERVERS.

Stdio example (most MCP servers run this way):
    MCP__ENABLED=true
    MCP__CLIENT_SERVERS='[{"name": "filesystem", "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"]}]'

HTTP example (for remotely-hosted MCP servers):
    MCP__CLIENT_SERVERS='[{"name": "my_remote_server", "transport": "http",
        "url": "http://mcp-server:8001/mcp"}]'

A server that needs a secret (for example a GitHub token) gets it through the
"env" field of its entry. Keep that line in .env or in your platform's secret
store, never in a committed file:
    MCP__CLIENT_SERVERS='[{"name": "github", "transport": "stdio",
        "command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
        "env": {"GITHUB_TOKEN": "ghp_..."}}]'

───────────────────────────────────────────────────────────────────────────────
TRANSPORT TYPES
───────────────────────────────────────────────────────────────────────────────
- stdio: The most common. Claude Desktop uses this. The MCP server runs as a
  child process; communication is via stdin/stdout. Best for local tools
  (filesystem, CLI wrappers).

- http: The MCP server is already running and accepts HTTP connections.
  Best for shared/remote servers in team environments.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MCPServerConfig(BaseModel):
    """Configuration for a single external MCP server connection.

    One entry per MCP server you want your agents to connect to.
    Secrets (API keys, tokens) belong in your .env file or your platform's
    secret store, never in a committed file. Hand them to the server through
    the `env` dict of its entry.

    Attributes:
        name: A short human-readable identifier for this server.
            Used in logs and error messages.  Must be unique across all servers.
        transport: How to connect to the server.
            - "stdio": Spawn the server as a subprocess (most common).
            - "http": Connect to an already-running HTTP server.
        command: The executable to run (stdio only).
            Examples: "npx", "python", "uvx", "/usr/local/bin/mcp-server"
        args: Command-line arguments for the executable (stdio only).
            Example: ["-y", "@modelcontextprotocol/server-filesystem", "/data"]
        env: Extra environment variables to pass to the subprocess (stdio only).
            Use this to hand the MCP server the secrets it needs.
            The values are passed as-is — the shell does NOT
            expand ${VAR} references here; expand them yourself if needed.
        url: The HTTP endpoint of a running MCP server (http only).
            Example: "http://localhost:8001/mcp"
    """

    name: str = Field(description="Unique identifier for this MCP server connection")
    transport: Literal["stdio", "http"] = Field(
        description="Connection transport: 'stdio' (subprocess) or 'http' (remote)"
    )

    # ── Stdio-specific ───────────────────────────────────────────────────────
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

    # ── HTTP-specific ────────────────────────────────────────────────────────
    url: str | None = Field(
        default=None,
        description="HTTP endpoint of a running MCP server (http transport only)",
    )


class MCPSettings(BaseModel):
    """Top-level MCP configuration.

    Nested inside the root Settings class as `settings.mcp`; variables
    start with MCP__ (for example MCP__ENABLED=true).

    Attributes:
        enabled: Master switch.  Set to false to disable all MCP integration
            without removing the server list.  Useful for
            environments where MCP servers aren't available (such as CI).
        client_servers: List of external MCP server connections your agents
            will have access to.  Each entry is an MCPServerConfig.
        server_name: The name this app advertises when running as an MCP
            server (used by Claude Desktop and other clients).
        server_version: Version string advertised by the MCP server.
        server_transport: How to run the built-in MCP server.
            - "stdio": Default. For Claude Desktop integration.
            - "http": Exposes an HTTP endpoint. It has no login yet, so it is
              only allowed when ENV is "dev" or "test".
        server_host: Host to bind when server_transport is "http".
        server_port: Port to bind when server_transport is "http".
        server_user_id: The user this MCP server acts as. The
            conversation:// resource only returns conversations that belong
            to this user, the same rule the REST API uses.
    """

    enabled: bool = Field(
        default=False,
        description="Master switch — set true to enable MCP client and/or server",
    )

    # ── Client settings (connecting TO external MCP servers) ─────────────────
    client_servers: list[MCPServerConfig] = Field(
        default_factory=list,
        description="External MCP servers your agents can use as tool providers",
    )

    # ── Server settings (exposing THIS app as an MCP server) ─────────────────
    server_name: str = Field(
        default="genai-template",
        description="Name this app advertises when acting as an MCP server",
    )
    server_version: str = Field(
        default="0.1.0",
        description="Version string advertised by the built-in MCP server",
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
