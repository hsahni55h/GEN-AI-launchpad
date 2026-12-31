"""Unit tests for the QA agent using Pydantic AI's TestModel.

TestModel provides deterministic responses without making actual API calls.
This lets us verify:
- The agent produces the expected output schema
- Tools are called with correct arguments
- System prompts are loaded correctly
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from pydantic_ai.models.test import TestModel
from tests.conftest import FakeVectorStore

from genai_template.agents.base import AgentDeps, TextOutput, output_text
from genai_template.agents.qa_agent import QAAnswer, create_qa_agent
from genai_template.agents.tools.retrieval import search_knowledge_base
from genai_template.prompts.yaml_store import YamlPromptStore
from genai_template.vectorstore.base import SearchResult


@pytest.fixture
def agent_deps() -> AgentDeps:
    """Create test agent dependencies."""
    return AgentDeps(
        conversation_id=uuid.uuid4(),
        user_id="test-user",
        vector_store=FakeVectorStore(),
        prompt_store=_make_prompt_store(),
    )


def _make_prompt_store():  # type: ignore[no-untyped-def]
    """Create a minimal prompt store for testing."""
    return YamlPromptStore(prompts_dir="prompts", hot_reload=False)


@pytest.mark.asyncio
async def test_qa_agent_returns_structured_output(agent_deps: AgentDeps) -> None:
    """Verify the QA agent returns a valid QAAnswer structure."""
    test_model = TestModel()
    agent = create_qa_agent(test_model)

    result = await agent.run("What is the capital of France?", deps=agent_deps)

    # TestModel returns a synthetic result matching the output schema
    assert isinstance(result.output, QAAnswer)
    assert result.output.answer  # non-empty answer
    assert 0.0 <= result.output.confidence <= 1.0


@pytest.mark.asyncio
async def test_qa_agent_with_custom_response(agent_deps: AgentDeps) -> None:
    """Test the agent with a custom TestModel response."""
    test_model = TestModel()
    agent = create_qa_agent(test_model)

    result = await agent.run("Tell me about AI", deps=agent_deps)

    # Verify structure
    assert isinstance(result.output, QAAnswer)
    assert isinstance(result.output.citations, list)


# ─── to_text() ───────────────────────────────────────────────────────────────


def test_qa_answer_to_text_is_the_answer() -> None:
    answer = QAAnswer(answer="Paris.", confidence=0.9)
    assert isinstance(answer, TextOutput)
    assert output_text(answer) == "Paris."


def test_output_text_passes_plain_strings_through() -> None:
    assert output_text("hello") == "hello"


def test_output_text_rejects_outputs_without_to_text() -> None:
    with pytest.raises(TypeError, match="to_text"):
        output_text(object())


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "used"), [(10_000, 20), (0, 1), (-3, 1), (7, 7)])
async def test_search_tool_holds_top_k_to_the_limit(
    agent_deps: AgentDeps, monkeypatch: pytest.MonkeyPatch, asked: int, used: int
) -> None:
    """The model picks top_k, but a search never asks the store for more than the limit (bug 51)."""
    seen: list[int] = []

    async def recording_search(query: str, top_k: int = 5, **kwargs: object) -> list[object]:
        seen.append(top_k)
        return []

    monkeypatch.setattr(agent_deps.vector_store, "search", recording_search)
    ctx = SimpleNamespace(deps=agent_deps)

    await search_knowledge_base(ctx, "refunds", top_k=asked)

    assert seen == [used]


@pytest.mark.asyncio
async def test_search_tool_names_the_source_of_each_result(
    agent_deps: AgentDeps, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LLM sees each chunk's source, so its citations can name the real document."""

    async def search(query: str, top_k: int = 5, **kwargs: object) -> list[SearchResult]:
        return [
            SearchResult(
                id="1", content="27 days off.", score=0.5, metadata={"source": "policy.txt"}
            ),
            SearchResult(id="2", content="No source here.", score=0.2, metadata={}),
        ]

    monkeypatch.setattr(agent_deps.vector_store, "search", search)
    ctx = SimpleNamespace(deps=agent_deps)

    text = await search_knowledge_base(ctx, "holiday")

    assert "[1] (score: 0.500) (source: policy.txt) 27 days off." in text
    assert "[2] (score: 0.200) No source here." in text
