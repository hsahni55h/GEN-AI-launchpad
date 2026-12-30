"""MCP client builder — converts config into Pydantic AI MCP server connections.

This module is the bridge between your YAML configuration and Pydantic AI's
MCP support.  It takes a list of MCPServerConfig objects (from settings) and
returns ready-to-use Pydantic AI MCP server objects that you can pass directly
to any Agent via the `mcp_servers` parameter.

───────────────────────────────────────────────────────────────────────────────
HOW THIS FITS INTO THE AGENT LIFECYCLE
───────────────────────────────────────────────────────────────────────────────
Pydantic AI agents discover MCP tools at the start of each run, not at
creation time.  So the flow is:

    1.  App starts → build_mcp_servers() creates MCPServer objects from config
    2.  DI container passes them to create_qa_agent(mcp_servers=...)
    3.  Agent is created with mcp_servers=[server1, server2, ...]
    4.  User sends a message → agent.run(message, deps=deps)
    5.  Pydantic AI connects to each MCP server, lists its tools
    6.  The LLM sees ALL tools (both regular tools AND MCP tools) in one list
    7.  LLM decides which tools to call — it cannot tell the difference between
        a regular tool and an MCP tool
    8.  After the run, Pydantic AI closes the MCP connections cleanly

───────────────────────────────────────────────────────────────────────────────
HOW TO USE IN AN AGENT FACTORY
───────────────────────────────────────────────────────────────────────────────
Agent factories (like create_qa_agent) accept an optional `mcp_servers`
parameter.  Pass the list from the DI container:

    # In containers.py — already wired for you
    mcp_servers = providers.Singleton(
        build_mcp_servers,
        configs=settings.provided.mcp.client_servers,
        enabled=settings.provided.mcp.enabled,
    )
    qa_agent = providers.Singleton(
        create_qa_agent,
        model=llm_model,
        mcp_servers=mcp_servers,
    )

    # In your agent factory — pattern already applied to create_qa_agent
    def create_my_agent(model, mcp_servers=None):
        agent = Agent(model, output_type=MyOutput, mcp_servers=mcp_servers or [])
        ...

───────────────────────────────────────────────────────────────────────────────
REAL-WORLD EXAMPLES
───────────────────────────────────────────────────────────────────────────────
After adding to your config (see mcp/settings.py for full config reference),
your agent can use these tools like any other:

    GitHub server → tools: create_issue, search_repos, get_file_contents, ...
    Filesystem server → tools: read_file, write_file, list_directory, ...
    Postgres server → tools: query, describe_table, list_tables, ...
    Slack server → tools: send_message, list_channels, get_thread, ...

The LLM decides when to call them based on the user's message.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from genai_template.mcp.settings import MCPServerConfig

logger = get_logger(__name__)

# Type alias — avoid importing pydantic_ai.mcp at the top level so the app
# still starts even if mcp_servers is empty (no MCP packages loaded unnecessarily)
MCPServer = Any


def build_mcp_servers(
    configs: list[MCPServerConfig],
    enabled: bool = True,
) -> list[MCPServer]:
    """Convert a list of MCPServerConfig objects into Pydantic AI MCP server instances.

    This is the single entry point for MCP client setup.  Call it once at
    startup (via the DI container Singleton provider) and reuse the result.

    When `enabled` is False or `configs` is empty, returns an empty list
    immediately — no packages are imported and no processes are spawned.
    This means MCP can be toggled off in CI (MCP__ENABLED=false) without code changes.

    Args:
        configs: List of server configurations from MCPSettings.client_servers.
        enabled: Master switch from MCPSettings.enabled.  Set False to disable
            all MCP integration without removing the config.

    Returns:
        List of Pydantic AI MCPServer objects ready to pass to Agent(mcp_servers=...).
        Returns [] if disabled or no configs provided.

    Raises:
        ImportError: If pydantic-ai's MCP module is not available (requires
            pydantic-ai >= 0.0.36).
        ValueError: If a config has invalid field combinations (e.g., stdio
            transport with no command, or http transport with no url).
    """
    if not enabled or not configs:
        logger.debug("MCP client disabled or no servers configured", enabled=enabled)
        return []

    # Lazy import — only load pydantic_ai.mcp when actually needed
    try:
        from pydantic_ai.mcp import MCPServerStdio, MCPServerStreamableHTTP
    except ImportError as exc:
        raise ImportError(
            "pydantic-ai MCP support requires pydantic-ai >= 0.0.36. "
            "Run: pip install 'pydantic-ai>=0.0.36'"
        ) from exc

    servers: list[MCPServer] = []

    for config in configs:
        server = _build_one_server(config, MCPServerStdio, MCPServerStreamableHTTP)
        if server is not None:
            servers.append(server)
            logger.info(
                "MCP server configured",
                name=config.name,
                transport=config.transport,
            )

    logger.info("MCP client ready", server_count=len(servers))
    return servers


def _build_one_server(
    config: MCPServerConfig,
    mcp_server_stdio: type,
    mcp_server_streamable_http: type,
) -> MCPServer | None:
    """Build a single MCP server object from its config.

    Extracted for testability — the MCP classes are injected so tests can
    provide fakes without importing pydantic-ai.

    Args:
        config: The server configuration.
        mcp_server_stdio: The Pydantic AI stdio server class.
        mcp_server_streamable_http: The Pydantic AI HTTP server class.

    Returns:
        A configured MCPServer object, or None if config validation fails
        (with a warning logged — we prefer degraded operation over hard crash).
    """
    if config.transport == "stdio":
        if not config.command:
            logger.warning(
                "Skipping stdio MCP server — 'command' is required for stdio transport",
                name=config.name,
            )
            return None

        return mcp_server_stdio(
            config.command,
            args=config.args,
            env=config.env if config.env else None,
        )

    elif config.transport == "http":
        if not config.url:
            logger.warning(
                "Skipping http MCP server — 'url' is required for http transport",
                name=config.name,
            )
            return None

        return mcp_server_streamable_http(config.url)

    else:
        # Should never happen — Pydantic validates the Literal field
        logger.warning("Unknown MCP transport, skipping", transport=config.transport)
        return None
