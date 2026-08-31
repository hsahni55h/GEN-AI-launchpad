"""Parallel tool execution helper — run multiple tool calls concurrently.

When a Pydantic AI agent decides it needs information from several sources
(e.g., search the knowledge base AND fetch from an external API), the tool
calls happen sequentially by default.  This module provides a helper that
lets you kick off multiple async operations at the same time from inside a
single tool function.

───────────────────────────────────────────────────────────────────────────────
WHEN TO USE THIS
───────────────────────────────────────────────────────────────────────────────
Use run_tools_parallel when a SINGLE tool needs to aggregate results from
multiple async sources.  Example: a "research" tool that simultaneously
queries the knowledge base, calls an external REST API, and reads a cache.

This is DIFFERENT from AgentOrchestrator.fan_out(), which dispatches the
same message to multiple *agents* in parallel.  The right abstraction:

  ┌─────────────────────────────────────────────────────────────────┐
  │  WITHIN an agent (one agent, multiple data sources)             │
  │  → use run_tools_parallel() in a tool function                  │
  │                                                                 │
  │  ACROSS agents (multiple agents, same message)                  │
  │  → use AgentOrchestrator.fan_out() in the service layer         │
  └─────────────────────────────────────────────────────────────────┘

───────────────────────────────────────────────────────────────────────────────
USAGE EXAMPLE
───────────────────────────────────────────────────────────────────────────────

    from genai_template.agents.tools.parallel import run_tools_parallel

    @agent.tool
    async def research(ctx: RunContext[AgentDeps], query: str) -> str:
        # Kick off three async lookups simultaneously
        results = await run_tools_parallel(
            ctx,
            [
                (search_knowledge_base, {"query": query, "top_k": 3}),
                (fetch_external_api,    {"endpoint": "/data", "q": query}),
                (read_from_cache,       {"key": query}),
            ],
        )
        # results[0] = knowledge base hits
        # results[1] = API response
        # results[2] = cached value (or None if not found)
        return combine_results(results)

Each callable in the list must be an async function that accepts RunContext
as its first argument (the standard Pydantic AI tool signature).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai import RunContext

    from genai_template.agents.base import AgentDeps

logger = get_logger(__name__)


async def run_tools_parallel(
    ctx: RunContext[AgentDeps],
    tool_calls: list[tuple[Callable[..., Coroutine[Any, Any, Any]], dict[str, Any]]],
    *,
    return_exceptions: bool = False,
) -> list[Any]:
    """Run multiple tool functions concurrently using asyncio.gather.

    Each element in `tool_calls` is a (async_function, kwargs) pair.
    The RunContext is automatically prepended as the first argument, so
    your tool functions can still access agent dependencies normally.

    Args:
        ctx: The current agent run context (passed through to every tool).
        tool_calls: List of (async_callable, kwargs_dict) pairs.
            Each callable must accept ctx as its first positional argument.
        return_exceptions: If True, exceptions are returned as values in the
            result list instead of being raised.  Useful when some tools are
            best-effort (e.g., cache lookup).  Defaults to False (first
            exception propagates and cancels other tasks).

    Returns:
        List of results in the same order as the input tool_calls list.

    Raises:
        Exception: If any tool raises and return_exceptions=False (default).

    Example with optional cache (won't crash if cache is unavailable):
        results = await run_tools_parallel(
            ctx,
            [
                (search_knowledge_base, {"query": query}),
                (check_cache,           {"key": query}),
            ],
            return_exceptions=True,
        )
        kb_results = results[0]  # may raise if KB is down and return_exceptions=False
        cached     = None if isinstance(results[1], Exception) else results[1]
    """
    if not tool_calls:
        return []

    # Build a coroutine for each (fn, kwargs) pair, injecting ctx first
    coroutines: list[Coroutine[Any, Any, Any]] = [
        fn(ctx, **kwargs) for fn, kwargs in tool_calls
    ]

    logger.debug(
        "Running tools in parallel",
        tool_count=len(tool_calls),
        tool_names=[fn.__name__ for fn, _ in tool_calls],
    )

    results: list[Any] = await asyncio.gather(
        *coroutines,
        return_exceptions=return_exceptions,
    )

    logger.debug(
        "Parallel tool execution completed",
        successes=sum(1 for r in results if not isinstance(r, Exception)),
        failures=sum(1 for r in results if isinstance(r, Exception)),
    )

    return results
