"""The knowledge-base search tool used by the QA agent.

search_knowledge_base lets the LLM look up document chunks in the vector
store (the database that finds text related to a question) and returns them
as numbered text the LLM can quote. It is also a small, complete example of
a tool: it takes RunContext[AgentDeps] first, reads services from
`ctx.deps`, and returns text. Register it with `agent.tool(search_knowledge_base)`.
"""

from __future__ import annotations

from pydantic_ai import RunContext

from genai_template.agents.base import AgentDeps
from genai_template.observability.logging import get_logger
from genai_template.settings import get_settings
from genai_template.vectorstore.base import clamp_top_k, vector_store_errors

logger = get_logger(__name__)


# pydantic-ai sends this function's docstring to the LLM as the tool
# description, so write it for the LLM: say what the tool finds and when to use it.
async def search_knowledge_base(
    ctx: RunContext[AgentDeps],
    query: str,
    top_k: int = 5,
) -> str:
    """Search the knowledge base for information relevant to the user's query.

    Args:
        ctx: The run context; the vector store is `ctx.deps.vector_store`.
        query: The search query to find relevant documents.
        top_k: Maximum number of results to return. The model picks this, so
            it is held to VECTOR_STORE__SEARCH_TOP_K.

    Returns:
        The results as numbered lines with their score and source, or a
        short message when nothing was found.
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

    # Include the source name so the LLM can cite the real document.
    formatted_parts: list[str] = []
    for i, result in enumerate(results, 1):
        source = result.metadata.get("source")
        label = f" (source: {source})" if source else ""
        formatted_parts.append(f"[{i}] (score: {result.score:.3f}){label} {result.content}")

    return "\n\n".join(formatted_parts)
