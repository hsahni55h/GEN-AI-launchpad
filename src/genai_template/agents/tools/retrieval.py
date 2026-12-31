"""Retrieval tool — searches the vector store for relevant knowledge.

This is an example tool that demonstrates how to:
- Access agent dependencies via RunContext
- Call an external service (vector store)
- Return structured data the LLM can use in its response

To add a new tool:
1. Define a function decorated with @<agent>.tool
2. Accept RunContext[AgentDeps] as the first parameter
3. Access dependencies via ctx.deps
4. Return data the model can use (strings, dicts, dataclasses)
"""

from __future__ import annotations

from pydantic_ai import RunContext

from genai_template.agents.base import AgentDeps
from genai_template.observability.logging import get_logger
from genai_template.settings import get_settings
from genai_template.vectorstore.base import clamp_top_k, vector_store_errors

logger = get_logger(__name__)


async def search_knowledge_base(
    ctx: RunContext[AgentDeps],
    query: str,
    top_k: int = 5,
) -> str:
    """Search the knowledge base for information relevant to the user's query.

    Args:
        ctx: Agent run context with injected dependencies.
        query: The search query to find relevant documents.
        top_k: Maximum number of results to return. The model picks this, so
            it is held to VECTOR_STORE__SEARCH_TOP_K.

    Returns:
        Formatted string of search results for the LLM to use.
    """
    top_k = clamp_top_k(top_k, get_settings().vector_store.search_top_k)
    logger.info(
        "Searching knowledge base",
        query=query,
        top_k=top_k,
        conversation_id=str(ctx.deps.conversation_id),
    )

    # A store failure becomes a VectorStoreError, so the API answers 502.
    with vector_store_errors():
        results = await ctx.deps.vector_store.search(query=query, top_k=top_k)

    if not results:
        return "No relevant documents found in the knowledge base."

    # Format results for the LLM
    formatted_parts: list[str] = []
    for i, result in enumerate(results, 1):
        formatted_parts.append(f"[{i}] (score: {result.score:.3f}) {result.content}")

    return "\n\n".join(formatted_parts)
