"""Run several async lookups at the same time from inside one tool.

Use run_tools_parallel when one tool needs data from several places, for
example the knowledge base, an outside API and a cache. Running them together
takes as long as the slowest one, not all of them added up. Each function must take
RunContext as its first argument, like any pydantic-ai tool.

Not to be confused with AgentOrchestrator.fan_out() (orchestrator.py), which
sends one message to several *agents* at once.

    @agent.tool
    async def research(ctx: RunContext[AgentDeps], query: str) -> str:
        kb_hits, api_data = await run_tools_parallel(ctx, [
            (search_knowledge_base, {"query": query, "top_k": 3}),
            (fetch_external_api, {"q": query}),
        ])
        return combine(kb_hits, api_data)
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
    """Run several tool functions at the same time and return all their results.

    `ctx` is passed as the first argument to every function, so they can
    use `ctx.deps` as usual.

    Args:
        ctx: The current agent run context.
        tool_calls: (async_function, keyword_arguments) pairs to run.
        return_exceptions: If True, a failing function's exception is put in
            the result list instead of being raised. Use it when some lookups
            are optional, such as a cache. If False (default), the first
            error is raised.

    Returns:
        One result per call, in the same order as `tool_calls`.

    Example:
        results = await run_tools_parallel(
            ctx,
            [(search_knowledge_base, {"query": query}), (check_cache, {"key": query})],
            return_exceptions=True,
        )
        cached = None if isinstance(results[1], Exception) else results[1]
    """
    if not tool_calls:
        return []

    coroutines: list[Coroutine[Any, Any, Any]] = [fn(ctx, **kwargs) for fn, kwargs in tool_calls]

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
