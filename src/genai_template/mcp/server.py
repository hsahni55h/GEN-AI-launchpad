"""Run this app as an MCP server, so other AI apps can use its chat and search.

What it is:
    MCP (Model Context Protocol) is a standard way for AI apps to share tools.
    This server offers two tools, `chat` (ask the app's QA agent) and
    `search_knowledge_base` (search the stored documents), plus one read-only
    resource, conversation://{id} (a saved conversation). Everything comes from
    the same ApplicationContainer as the REST API, so both use the same model,
    prompts and stores.

When to use it:
    When an MCP client such as Claude Desktop should use your knowledge base.
    It runs as its own process: with the default in_memory store it does not
    see documents uploaded through the REST API, so use a shared store for
    that. Only conversation:// needs the database.

How to use it:
    uv sync --extra mcp
    python -m genai_template.mcp.server                  # stdio, for Claude Desktop
    python -m genai_template.mcp.server --transport http --port 8001   # dev/test only

    In claude_desktop_config.json, add under "mcpServers" (use uv's full
    path if Claude Desktop can't find it):
        "genai-template": {"command": "uv",
                           "args": ["--directory", "/absolute/path/to/GEN-AI-launchpad",
                                    "run", "python", "-m", "genai_template.mcp.server"],
                           "env": {"MCP__SERVER_USER_ID": "alice",
                                   "DATABASE_URL": "postgresql+asyncpg://...",
                                   "REDIS_URL": "redis://localhost:6379/0"}}
    Settings not in "env" come from the project's .env (e.g. LLM__MODEL).
    The chat tool needs the same database and Redis as the API.

    The server acts as one user (MCP__SERVER_USER_ID) and only shows that
    user's conversations. Clients get generic error messages; details go to
    the log. HTTP has no login yet, so it only starts when ENV is dev or test.

How to change it:
    Add a tool in _register_tools() with @mcp.tool(). Its docstring is the
    description the client's LLM reads, so write it for the LLM. Add read-only
    data in _register_resources() with @mcp.resource("name://{id}").
"""

from __future__ import annotations

import argparse
import sys
import uuid
from typing import TYPE_CHECKING, Any

from genai_template.observability.logging import get_logger, setup_logging
from genai_template.settings import DEV_MODE_ALLOWED_ENVS, get_settings
from genai_template.vectorstore.base import clamp_top_k

if TYPE_CHECKING:
    from genai_template.containers import ApplicationContainer
    from genai_template.memory.conversation_repo import ConversationRepo
    from genai_template.settings import Settings

logger = get_logger(__name__)

# What MCP clients see when something fails. Details go to the server log only.
GENERIC_ERROR_MESSAGE = "Sorry, something went wrong. Please try again later."


async def read_owned_conversation(
    repo: ConversationRepo, conversation_id: str, user_id: str
) -> str:
    """Return a conversation as text, but only if it belongs to `user_id`.

    Same rule as the REST API (api/v1/sessions.py): someone else's
    conversation gets the same "not found" reply as a missing one, so a
    caller can't find out which ids exist.

    Args:
        repo: Where conversations are stored.
        conversation_id: The conversation's UUID, as text.
        user_id: The user the caller acts as.

    Returns:
        The messages, oldest first, or a short "invalid id" / "not found" message.
    """
    try:
        conv_uuid = uuid.UUID(conversation_id)
    except ValueError:
        return f"Invalid conversation ID format: '{conversation_id}'. Expected a UUID."

    not_found = f"Conversation {conversation_id} not found."
    conversation = await repo.get_conversation(conv_uuid)
    if conversation is None or conversation.user_id != user_id:
        return not_found

    messages = await repo.get_messages(conv_uuid)
    if not messages:
        return not_found

    lines: list[str] = [f"Conversation: {conversation_id}", "=" * 60]
    for msg in messages:
        role_label = msg.role.upper().ljust(10)
        lines.append(f"{role_label} {msg.content}")
        if msg.created_at:
            lines.append(f"           [{msg.created_at.isoformat()}]")
        lines.append("")
    return "\n".join(lines)


def _create_mcp_server(
    host: str | None = None,
    port: int | None = None,
    container: ApplicationContainer | None = None,
) -> Any:
    """Build the FastMCP server with all tools and resources, without starting it.

    Kept apart from main() so tests can build the server and call its tools.

    Args:
        host: Address for HTTP. Defaults to MCP__SERVER_HOST. stdio ignores it.
        port: Port for HTTP. Defaults to MCP__SERVER_PORT. stdio ignores it.
            FastMCP needs both when it is built, not when it is run.
        container: The app's dependency container (the object that builds and
            shares the app's parts). Leave it out to build one from the normal
            settings; tests pass one with some parts swapped for fakes.

    Returns:
        A FastMCP server, ready to run().

    Raises:
        ImportError: If the "mcp" package is not installed.
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "The 'mcp' package is required to run the MCP server. "
            "Install it with: pip install 'genai-template[mcp]' or uv add mcp"
        ) from exc

    from dependency_injector import providers

    from genai_template.containers import ApplicationContainer

    if container is None:
        container = ApplicationContainer()
        container.settings.override(providers.Object(get_settings()))
    settings = container.settings()
    mcp = FastMCP(
        settings.mcp.server_name,
        host=host or settings.mcp.server_host,
        port=port or settings.mcp.server_port,
    )

    # Nothing (agent, store, database) is built until a tool first asks for it.
    _register_tools(mcp, settings, container)

    _register_resources(mcp, settings, container)

    return mcp


def _register_tools(mcp: Any, settings: Settings, container: ApplicationContainer) -> None:
    """Add the MCP tools to the server.

    Each tool is a function with @mcp.tool(). Its docstring becomes the tool
    description the client sees, and its type hints become the tool's
    parameters. A tool gets shared parts (agent, vector store) from `container`.
    """
    # The MCP library's decorators have no type hints, so mypy needs the
    # "type: ignore[untyped-decorator]" on each one. It changes nothing at runtime.

    @mcp.tool()  # type: ignore[untyped-decorator]
    async def chat(message: str) -> str:
        """Ask the assistant a question and get its answer.

        The assistant searches the knowledge base when it helps, then answers.
        Each call starts a new conversation; earlier calls are not remembered.
        Use this for an answer; use search_knowledge_base for raw excerpts.

        Args:
            message: The question or message for the assistant.

        Returns:
            The answer as text, ending with how confident the assistant is.
        """
        logger.info("MCP tool called: chat", preview=message[:80])

        try:
            from genai_template.agents.base import AgentDeps

            # No history is kept between calls. To add memory, accept a
            # conversation_id and load the history with
            # container.conversation_manager(), like ChatService does.
            agent = container.qa_agent()
            deps = AgentDeps(
                conversation_id=uuid.uuid4(),
                user_id=settings.mcp.server_user_id,
                vector_store=container.vector_store(),
                prompt_store=container.prompt_store(),
            )
            result = await agent.run(message, deps=deps)
            return f"{result.output.to_text()}\n\n[confidence: {result.output.confidence:.0%}]"

        except Exception:
            # Details go to the log only, so hosts, keys and paths never reach
            # the client.
            logger.exception("MCP chat tool error")
            return GENERIC_ERROR_MESSAGE

    @mcp.tool()  # type: ignore[untyped-decorator]
    async def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """Search the knowledge base and return the best matching excerpts.

        Use this to see the source material itself, not an answer written by
        the assistant. Results are sorted best match first.

        Args:
            query: A question or some keywords.
            top_k: How many excerpts to return (default 5). Capped by the
                VECTOR_STORE__SEARCH_TOP_K setting.

        Returns:
            Each excerpt with its score and source, or a "nothing found" message.
        """
        logger.info("MCP tool called: search_knowledge_base", query=query[:80])

        try:
            store = container.vector_store()
            limit = settings.vector_store.search_top_k
            results = await store.search(query=query, top_k=clamp_top_k(top_k, limit))

            if not results:
                return "No relevant documents found in the knowledge base."

            lines: list[str] = [f"Found {len(results)} result(s) for: '{query}'\n"]
            for i, r in enumerate(results, 1):
                lines.append(f"[{i}] Score: {r.score:.3f}")
                lines.append(r.content)
                if r.metadata:
                    source = r.metadata.get("source", "")
                    if source:
                        lines.append(f"    Source: {source}")
                lines.append("")

            return "\n".join(lines)

        except Exception:
            logger.exception("MCP search tool error")
            return GENERIC_ERROR_MESSAGE

    # Add more tools here, for example:
    #
    #   @mcp.tool()  # type: ignore[untyped-decorator]
    #   async def my_tool(param: str) -> str:
    #       """One sentence the client's LLM reads to decide when to call it."""
    #       return str(await some_service.do_something(param))
    #
    # No other wiring is needed.


def _register_resources(mcp: Any, settings: Settings, container: ApplicationContainer) -> None:
    """Add the MCP resources to the server.

    A resource is read-only data a client can fetch by address, like a GET
    request in a REST API. A part in {braces} in the address is a parameter.
    """

    @mcp.resource("conversation://{conversation_id}")  # type: ignore[untyped-decorator]
    async def get_conversation(conversation_id: str) -> str:
        """Read all messages of a saved conversation, oldest first.

        Args:
            conversation_id: The conversation's UUID.

        Returns:
            The messages as text, or a "not found" message.

        Note:
            Needs the database from DATABASE_URL with its tables created
            (make migrate). The tools work without it.
        """
        logger.info("MCP resource read: conversation", conversation_id=conversation_id)

        try:
            return await read_owned_conversation(
                container.conversation_repo(),
                conversation_id,
                user_id=settings.mcp.server_user_id,
            )
        except Exception:
            logger.exception("MCP conversation resource error")
            return GENERIC_ERROR_MESSAGE

    # Add more resources here, for example:
    #
    #   @mcp.resource("myresource://{id}")  # type: ignore[untyped-decorator]
    #   async def my_resource(id: str) -> str:
    #       """What this resource contains."""
    #       data = await fetch_data(id)
    #       return json.dumps(data, indent=2)


def main() -> None:
    """Read the command-line options and run the MCP server until it is stopped.

    Options win over settings: --transport, --host and --port override
    MCP__SERVER_TRANSPORT, MCP__SERVER_HOST and MCP__SERVER_PORT.

    Raises:
        SystemExit: If HTTP is asked for and ENV is not "dev" or "test".

    Example:
        python -m genai_template.mcp.server
        python -m genai_template.mcp.server --transport http --port 8001
    """
    parser = argparse.ArgumentParser(
        description="GenAI Template MCP Server — exposes chat and knowledge-base tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Stdio mode (Claude Desktop, local tools)
  python -m genai_template.mcp.server

  # HTTP mode (local testing only; refused unless ENV is dev or test)
  python -m genai_template.mcp.server --transport http --port 8001
        """,
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=None,
        help="Transport mode. Defaults to the value of mcp.server_transport in settings.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Host to bind (http transport only). Defaults to mcp.server_host in settings.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to bind (http transport only). Defaults to mcp.server_port in settings.",
    )

    args = parser.parse_args()
    settings = get_settings()
    # Logs go to stderr: in stdio mode stdout carries the MCP messages, and a
    # log line there would confuse the client.
    setup_logging(settings, stream=sys.stderr)

    transport = args.transport or settings.mcp.server_transport
    host = args.host or settings.mcp.server_host
    port = args.port or settings.mcp.server_port

    # HTTP has no login yet, so anyone who can reach the port could use it.
    # Only allow it on a developer's machine.
    if transport == "http":
        if settings.env not in DEV_MODE_ALLOWED_ENVS:
            raise SystemExit(
                f"Refusing to start the MCP server over HTTP with ENV='{settings.env}': "
                "the HTTP transport has no authentication yet. Use stdio instead."
            )
        logger.warning("MCP HTTP transport has NO authentication. Use it only locally.")

    mcp = _create_mcp_server(host=host, port=port)

    logger.info(
        "Starting MCP server",
        name=settings.mcp.server_name,
        transport=transport,
        host=host if transport == "http" else "stdio",
        port=port if transport == "http" else None,
    )

    if transport == "stdio":
        mcp.run()  # runs until the client closes stdin
    else:
        mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
