"""Connect your agents to external MCP servers, so they can use those servers' tools.

What it is:
    MCP (Model Context Protocol) is a standard way for AI apps to share tools.
    Many ready-made MCP servers exist (GitHub, file system, Slack, ...). This
    file turns the server list in your settings into pydantic-ai MCP server
    objects. Give them to an agent and the LLM sees their tools next to the
    agent's own tools, and can call them the same way.

When to use it:
    When you want an agent to use tools someone else already built, without
    writing the tool code yourself. If no servers are set, nothing happens.

How to use it:
    Set MCP__ENABLED=true and MCP__CLIENT_SERVERS (see settings.py).
    containers.py already calls build_mcp_servers() once at start-up and passes
    the result to create_qa_agent(). The agent connects to each server and
    lists its tools when a run starts.

        servers = build_mcp_servers(settings.mcp.client_servers, settings.mcp.enabled)
        agent = Agent(model, toolsets=servers)

How to change it:
    To give another agent these tools, add an `mcp_servers` argument to its
    factory, pass `toolsets=mcp_servers or []` to Agent, and wire it in
    containers.py like the QA agent. To support a new transport, add a branch
    to _build_one_server().
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from genai_template.mcp.settings import MCPServerConfig

logger = get_logger(__name__)

# Plain alias instead of the real class: pydantic_ai.mcp is only imported when a
# server is actually configured, so the app runs without the "mcp" extra.
MCPServer = Any


def build_mcp_servers(
    configs: list[MCPServerConfig],
    enabled: bool = True,
) -> list[MCPServer]:
    """Build one pydantic-ai MCP server object per entry in the settings.

    Call it once at start-up and reuse the result. When `enabled` is False or
    the list is empty it returns [] right away, without importing anything.
    An entry that is missing its `command` (stdio) or `url` (http) is skipped
    with a warning in the log, so one bad entry doesn't stop the app.

    Args:
        configs: The servers from MCP__CLIENT_SERVERS.
        enabled: The MCP__ENABLED switch.

    Returns:
        Objects to pass to Agent(toolsets=...), or [] when MCP is off.

    Raises:
        ImportError: If the "mcp" extra is not installed (`uv sync --extra mcp`).

    Example:
        servers = build_mcp_servers(settings.mcp.client_servers, settings.mcp.enabled)
        agent = Agent(model, toolsets=servers)
    """
    if not enabled or not configs:
        logger.debug("MCP client disabled or no servers configured", enabled=enabled)
        return []

    # Import here, not at the top, so the "mcp" extra is only needed when used.
    try:
        from pydantic_ai.mcp import MCPServerStdio, MCPServerStreamableHTTP
    except ImportError as exc:
        raise ImportError(
            "MCP support is not installed. Install it with: uv sync --extra mcp"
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
    """Build one MCP server object, or return None if the entry is incomplete.

    A skipped entry is logged as a warning. The two pydantic-ai classes are
    passed in, so tests can pass fakes instead.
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
        # Settings validation only allows "stdio" or "http"; this is a safety net.
        logger.warning("Unknown MCP transport, skipping", transport=config.transport)
        return None
