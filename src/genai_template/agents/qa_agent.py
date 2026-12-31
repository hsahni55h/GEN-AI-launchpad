"""The example question-answering (QA) agent: copy it to build your own.

It answers questions using the knowledge base and returns a structured
QAAnswer (the answer, the sources it used, and a confidence score). Its
instructions come from the prompt store (prompts/system/qa_agent.yaml). It
has one tool, search_knowledge_base. When MCP__ENABLED=true and
MCP__CLIENT_SERVERS lists servers, it also gets their tools; MCP (Model
Context Protocol) is a standard way to offer tools from another program, and
the LLM uses them just like its own tools.

To make a new agent: copy this file, write your output model with a
to_text() method, add your tools, add a prompt in prompts/system/, and wire
it in containers.py (that file's top docstring lists the steps).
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


class Citation(BaseModel):
    """One source document the answer was based on."""

    source: str = Field(description="Document or source identifier")
    relevance_score: float = Field(description="How relevant this source is (0-1)")


class QAAnswer(BaseModel):
    """The QA agent's reply: the answer, its sources and a confidence score.

    `answer` comes first and the other fields have defaults on purpose. While
    streaming, pydantic-ai checks the half-written reply against this model
    after every piece. If a later field were required, the half-written reply
    would only be valid at the very end, so nothing could stream word by word.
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


def create_qa_agent(
    model: Model[Any],
    mcp_servers: list[Any] | None = None,
) -> Agent[AgentDeps, QAAnswer]:
    """Build the QA agent for the given LLM model.

    It is a function rather than a ready-made agent so containers.py can pass
    in the configured model, and tests can pass pydantic-ai's TestModel.

    Args:
        model: The LLM to use (from build_model(), or TestModel in tests).
        mcp_servers: pydantic-ai MCP server objects whose tools the agent may
            also call. None or [] means no MCP tools. containers.py passes
            the servers built from the MCP__ settings.

    Example:
        agent = create_qa_agent(build_model(settings.llm))
        result = await agent.run("What is our refund policy?", deps=deps)
        print(result.output.answer)
    """
    # pydantic-ai calls each MCP server a "toolset": a bundle of tools.
    agent: Agent[AgentDeps, QAAnswer] = Agent(
        model,
        output_type=QAAnswer,
        toolsets=mcp_servers or [],
        tool_retries=2,
        output_retries=2,
    )

    if mcp_servers:
        logger.info("QA agent created with MCP servers", mcp_server_count=len(mcp_servers))

    # @agent.instructions (not @agent.system_prompt) is sent on every run. A
    # system prompt is only sent when there is no history, so it would go
    # missing on later turns once old messages were trimmed.
    @agent.instructions
    async def load_system_prompt(ctx: RunContext[AgentDeps]) -> str:
        """Load the instructions from the prompt store, or use a built-in default."""
        try:
            return await ctx.deps.prompt_store.render("system/qa_agent")
        except Exception:
            logger.warning("Failed to load prompt from store, using fallback")
            return (
                "You are a helpful Q&A assistant. Answer questions accurately based on "
                "the knowledge base. If you don't know the answer, say so. Always cite "
                "your sources when possible."
            )

    agent.tool(search_knowledge_base)

    return agent
