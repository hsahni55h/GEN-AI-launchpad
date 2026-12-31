"""Example QA agent — demonstrates structured output, tools, dynamic prompts, and MCP.

This agent:
- Produces structured output (QAAnswer with citations and confidence)
- Has one built-in tool (search_knowledge_base) wired to the vector store
- Loads system instructions dynamically from the prompt store
- Optionally connects to external MCP servers for additional tools
- Can be used as a reference when building new agents

To create a new agent, copy this file and:
1. Define your output model (like QAAnswer), with a to_text() method that
   returns the text to show the user (see TextOutput in agents/base.py)
2. Register tools specific to your domain
3. Create a prompt in prompts/system/<your_agent>.yaml
4. Wire it in containers.py
5. Call it from a service

───────────────────────────────────────────────────────────────────────────────
MCP TOOLS
───────────────────────────────────────────────────────────────────────────────
When MCP__ENABLED is true and MCP__CLIENT_SERVERS lists some servers,
this agent automatically gains access to those external MCP tools alongside
its built-in search_knowledge_base tool.  The LLM decides which tools to use
based on the user's message — it cannot tell the difference between a built-in
tool and an MCP tool.

To see which MCP tools are available: start your configured MCP servers and
check the logs — Pydantic AI lists discovered tools at debug level.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model

from genai_template.agents.base import AgentDeps
from genai_template.agents.tools.retrieval import search_knowledge_base
from genai_template.observability.logging import get_logger

logger = get_logger(__name__)


# ─── Structured Output Models ────────────────────────────────────────────────
class Citation(BaseModel):
    """A citation referencing a source document."""

    source: str = Field(description="Document or source identifier")
    relevance_score: float = Field(description="How relevant this source is (0-1)")


class QAAnswer(BaseModel):
    """Structured response from the QA agent.

    `answer` comes first and the other fields have defaults on purpose: while
    streaming, pydantic-ai checks the half-written output against this model
    after every chunk. If a later field were required, the half-written
    output would not be valid until the very end, and nothing could be
    streamed word by word.
    """

    answer: str = Field(description="The answer to the user's question")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Sources used to construct the answer",
    )
    confidence: float = Field(
        default=0.0,
        description="Agent's confidence in the answer (0-1)",
        ge=0.0,
        le=1.0,
    )

    def to_text(self) -> str:
        """Return the answer text (see agents/base.py TextOutput)."""
        return self.answer


# ─── Agent Construction ──────────────────────────────────────────────────────
def create_qa_agent(
    model: Model[Any],
    mcp_servers: list[Any] | None = None,
) -> Agent[AgentDeps, QAAnswer]:
    """Factory function to create the QA agent with the given LLM model.

    We use a factory instead of a module-level agent so the model can be
    injected from the DI container (and overridden in tests with TestModel).

    Args:
        model: The LLM model to use (from build_model() or TestModel in tests).
        mcp_servers: Optional list of Pydantic AI MCPServer objects.  When
            provided, the agent gains access to all tools exposed by those
            servers in addition to its built-in search_knowledge_base tool.
            Pass None or [] to run without MCP (default). They are given
            to pydantic-ai as `toolsets`.

            In the DI container, this is wired from the `mcp_servers`
            Singleton which builds server connections from config automatically.
            To disable MCP for this agent specifically, pass mcp_servers=[].

    Returns:
        A configured Agent[AgentDeps, QAAnswer] ready to use.
    """
    # Each MCP server is a "toolset": a bundle of tools the agent can call.
    agent: Agent[AgentDeps, QAAnswer] = Agent(
        model,
        output_type=QAAnswer,
        toolsets=mcp_servers or [],  # empty list = no MCP tools (safe default)
        tool_retries=2,
        output_retries=2,
    )

    if mcp_servers:
        logger.info("QA agent created with MCP servers", mcp_server_count=len(mcp_servers))

    # ─── Dynamic system instructions from prompt store ───────────────────────
    # @agent.instructions (not @agent.system_prompt) is sent on every run. A
    # system prompt is only sent when there is no message history, so on turn
    # 2 and later it would be missing once old messages were trimmed.
    @agent.instructions
    async def load_system_prompt(ctx: RunContext[AgentDeps]) -> str:
        """Load system instructions from the prompt store (DB → YAML fallback)."""
        try:
            return await ctx.deps.prompt_store.render("system/qa_agent")
        except Exception:
            logger.warning("Failed to load prompt from store, using fallback")
            return (
                "You are a helpful Q&A assistant. Answer questions accurately based on "
                "the knowledge base. If you don't know the answer, say so. Always cite "
                "your sources when possible."
            )

    # ─── Register tools ──────────────────────────────────────────────────────
    agent.tool(search_knowledge_base)

    return agent
