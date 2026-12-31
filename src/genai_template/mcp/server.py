"""MCP server — exposes this app's capabilities to external MCP clients.

Running this server lets Claude Desktop, other AI apps, or any MCP-compatible
tool use your knowledge base and chat capabilities as first-class tools —
without calling your REST API directly.

───────────────────────────────────────────────────────────────────────────────
QUICK START
───────────────────────────────────────────────────────────────────────────────
1.  Install the mcp extra:
        uv sync --extra mcp

2.  Set environment variables (the same ones your FastAPI app uses, also
    read from .env):
        export LLM__MODEL=openai:gpt-4o      # or "test" for a fake offline model
        export LLM__API_KEY=sk-...

3.  Run the server (stdio — for Claude Desktop):
        python -m genai_template.mcp.server

4.  Or run as HTTP (local testing only — see SECURITY below):
        python -m genai_template.mcp.server --transport http --port 8001

───────────────────────────────────────────────────────────────────────────────
CLAUDE DESKTOP INTEGRATION
───────────────────────────────────────────────────────────────────────────────
Add this to your claude_desktop_config.json:

    {
      "mcpServers": {
        "genai-template": {
          "command": "python",
          "args": ["-m", "genai_template.mcp.server"],
          "env": {
            "LLM__MODEL": "openai:gpt-4o",
            "LLM__API_KEY": "sk-..."
          }
        }
      }
    }

After restarting Claude Desktop, you'll see the tools in the hammer menu.

───────────────────────────────────────────────────────────────────────────────
WHAT'S EXPOSED
───────────────────────────────────────────────────────────────────────────────
Tools (callable actions):
  • chat                   — Send a message and get a structured AI response
  • search_knowledge_base  — Query the vector store directly

Resources (readable data):
  • conversation://{id}    — Read the message history of a conversation
                             (only conversations owned by mcp.server_user_id)

───────────────────────────────────────────────────────────────────────────────
SECURITY
───────────────────────────────────────────────────────────────────────────────
- The server acts as one user: mcp.server_user_id (default "mcp-user").
  conversation://{id} only returns a conversation if it belongs to that user,
  the same rule the REST API uses. Someone else's conversation gets the same
  "not found" answer as a missing one, so IDs can't be probed.
- Error messages sent back to the client are generic. The real error is only
  written to the server log, so internal details (hosts, paths, SQL) don't leak.
- The HTTP transport has no login yet, so main() refuses to start it unless
  ENV is "dev" or "test". stdio is fine: only the program that started the
  server (e.g. Claude Desktop on your machine) can talk to it.

───────────────────────────────────────────────────────────────────────────────
HOW TO ADD MORE TOOLS
───────────────────────────────────────────────────────────────────────────────
Use the @mcp.tool() decorator.  The function's docstring becomes the tool
description that clients (and LLMs) see.

    @mcp.tool()  # type: ignore[untyped-decorator]
    async def my_new_tool(param: str) -> str:
        \"\"\"One-sentence description of what this tool does.\"\"\"
        # Implementation here
        result = await some_service.do_something(param)
        return str(result)

───────────────────────────────────────────────────────────────────────────────
DESIGN NOTES
───────────────────────────────────────────────────────────────────────────────
- The server is intentionally stateless between tool calls.  Each call to
  `chat` creates a fresh agent run (no conversation memory is maintained
  through the MCP server itself).  If you need multi-turn memory, use the
  conversation_id parameter and retrieve history via the resource endpoint.

- The server is built from the same ApplicationContainer as the FastAPI
  app, so every tool uses the app's configured parts: `chat` runs the app's
  QA agent (same model, same prompt from the prompt store, same document
  search), `search_knowledge_base` uses the app's vector store, and
  conversation:// uses the app's conversation repository. Change a setting
  once and both the REST API and the MCP server follow it.
  The server is a separate process, so with the default in_memory store it
  does not see documents ingested through the REST API; use a shared store
  for that. Only the conversation:// resource needs the database.

- Secrets must be passed as environment variables — never hardcoded here or
  in claude_desktop_config.json (except in the `env` block, which is stored
  locally on the developer's machine and never committed).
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

    This is the same ownership rule as the REST API (sessions.py): a
    conversation that belongs to someone else gets exactly the same "not found"
    reply as one that doesn't exist, so a caller can't find out which IDs are real.

    Args:
        repo: Where conversations are stored.
        conversation_id: The conversation's UUID, as text.
        user_id: The user the caller is acting as.

    Returns:
        The conversation, oldest message first, or a short "not found" message.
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


# ─── Server setup ────────────────────────────────────────────────────────────
def _create_mcp_server(
    host: str | None = None,
    port: int | None = None,
    container: ApplicationContainer | None = None,
) -> Any:
    """Build and return a configured FastMCP server instance.

    Separated from main() so the server object can be imported and tested
    without actually running it.

    Args:
        host: Address for the HTTP transport. Defaults to MCP__SERVER_HOST.
        port: Port for the HTTP transport. Defaults to MCP__SERVER_PORT.
            FastMCP takes these when it is built, not when it is run.
            stdio ignores both.
        container: The app's dependency container. Leave it out to build one
            from the normal settings (what main() does). Tests pass their
            own container with some parts swapped for fakes.

    Returns:
        A FastMCP server with tools and resources registered.

    Raises:
        ImportError: If the 'mcp' package is not installed.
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

    # The tools get every shared part (agents, prompt store, vector store,
    # database) from the same container the FastAPI app uses. Nothing is
    # built until a tool asks for it.
    # ── Register tools ───────────────────────────────────────────────────────
    _register_tools(mcp, settings, container)

    # ── Register resources ───────────────────────────────────────────────────
    _register_resources(mcp, settings, container)

    return mcp


def _register_tools(mcp: Any, settings: Settings, container: ApplicationContainer) -> None:
    """Register all MCP tools on the server.

    `container` is the app's ApplicationContainer; a tool that needs a shared
    part (vector store, services) asks the container for it.

    Each tool is a function decorated with @mcp.tool().  The function's
    docstring is the description exposed to clients.  Type annotations on
    parameters become the tool's JSON schema automatically.

    To add a new tool: copy one of the patterns below, change the function
    name and docstring, and implement the body.
    """

    # ── Tool 1: chat ─────────────────────────────────────────────────────────
    # The MCP library's decorators have loose type hints, so mypy needs the
    # "type: ignore[untyped-decorator]" on each one. It changes nothing at runtime.

    @mcp.tool()  # type: ignore[untyped-decorator]
    async def chat(message: str) -> str:
        """Send a message to the AI assistant and get a response.

        This calls the QA agent with the given message.  The agent can search
        the knowledge base before answering.

        Use this tool when you want to ask a question about the knowledge base
        or get an AI-generated answer to any query.

        Args:
            message: The question or message to send to the assistant.

        Returns:
            The assistant's answer as a plain string.
        """
        logger.info("MCP tool called: chat", preview=message[:80])

        try:
            from genai_template.agents.base import AgentDeps

            # The app's own QA agent: same model, same instructions from the
            # prompt store, same document search tool as the REST /chat.
            # Each call is a fresh one-off conversation (no history is kept).
            # To add memory: accept a conversation_id and load the history
            # with container.conversation_manager(), like ChatService does.
            agent = container.qa_agent()
            deps = AgentDeps(
                conversation_id=uuid.uuid4(),
                user_id=settings.mcp.server_user_id,
                vector_store=container.vector_store(),
                prompt_store=container.prompt_store(),
            )
            result = await agent.run(message, deps=deps)
            # Add the confidence so the client knows how sure the answer is.
            return f"{result.output.to_text()}\n\n[confidence: {result.output.confidence:.0%}]"

        except Exception:
            # Full details go to the server log only. The client gets a generic
            # message, so internal details (hosts, keys, paths) never leak out.
            logger.exception("MCP chat tool error")
            return GENERIC_ERROR_MESSAGE

    # ── Tool 2: search_knowledge_base ────────────────────────────────────────

    @mcp.tool()  # type: ignore[untyped-decorator]
    async def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """Search the knowledge base for documents relevant to a query.

        Returns the most relevant document excerpts ranked by relevance score.
        Use this tool when you want raw search results rather than an AI-generated
        answer — for example, when you want to see what source material exists on
        a topic before asking a follow-up question.

        Args:
            query: The search query.  Can be a natural-language question or
                keywords.
            top_k: Maximum number of results to return.  Defaults to 5 and
                is held to VECTOR_STORE__SEARCH_TOP_K (20 by default).

        Returns:
            Formatted search results with relevance scores, or a message
            indicating no results were found.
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
                lines.append("")  # blank line between results

            return "\n".join(lines)

        except Exception:
            logger.exception("MCP search tool error")
            return GENERIC_ERROR_MESSAGE

    # ── Add more tools here ───────────────────────────────────────────────────
    # Pattern:
    #
    #   @mcp.tool()
    #   async def my_tool(param: str) -> str:
    #       \"\"\"One-sentence description for the client.\"\"\"
    #       result = await some_service.do_something(param)
    #       return str(result)
    #
    # The tool is immediately available after registration — no other wiring needed.


def _register_resources(mcp: Any, settings: Settings, container: ApplicationContainer) -> None:
    """Register MCP resources on the server.

    Resources are read-only data endpoints (like GET endpoints in REST).
    Clients can read them but not modify them.  Use resources for data that
    a client might want to inspect before or after calling a tool.

    Resource URIs use the {variable} template syntax to accept parameters.
    Like the tools, resources get shared parts (here the conversation
    repository) from the app's container.
    """

    # ── Resource: conversation history ───────────────────────────────────────

    @mcp.resource("conversation://{conversation_id}")  # type: ignore[untyped-decorator]
    async def get_conversation(conversation_id: str) -> str:
        """Read the message history of a conversation.

        Returns all messages in the conversation as formatted text, oldest
        first.  Useful for reviewing what was discussed before calling the
        `chat` tool to continue the conversation.

        Args:
            conversation_id: The UUID of the conversation to retrieve.

        Returns:
            Formatted conversation history, or an error message if not found.

        Note:
            This resource needs the database from DATABASE_URL, with its
            tables created (make migrate).  The tools work without it.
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

    # ── Add more resources here ───────────────────────────────────────────────
    # Pattern:
    #
    #   @mcp.resource("myresource://{id}")
    #   async def my_resource(id: str) -> str:
    #       \"\"\"Description of what this resource contains.\"\"\"
    #       data = await fetch_data(id)
    #       return json.dumps(data, indent=2)


# ─── Entry point ─────────────────────────────────────────────────────────────
def main() -> None:
    """Parse CLI arguments and run the MCP server.

    Usage:
        python -m genai_template.mcp.server                        # stdio (default)
        python -m genai_template.mcp.server --transport http       # HTTP server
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
    # Logs go to stderr: in stdio mode, stdout carries the MCP messages and a
    # stray log line there would confuse the client.
    setup_logging(settings, stream=sys.stderr)

    # CLI args override settings; settings override hardcoded defaults
    transport = args.transport or settings.mcp.server_transport
    host = args.host or settings.mcp.server_host
    port = args.port or settings.mcp.server_port

    # The HTTP transport has no login yet, so anyone who can reach the port
    # could use it. Only allow it on a developer's machine.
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
        mcp.run()  # blocks until stdin is closed
    else:
        mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
