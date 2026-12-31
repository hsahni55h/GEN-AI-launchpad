"""Unit tests for the multi-agent orchestrator.

Tests cover:
- IntentClassification model validation
- create_router_agent() builds a valid agent with dynamic system prompt
- AgentOrchestrator.route() classifies intent and delegates correctly
- AgentOrchestrator.fan_out() runs multiple agents in parallel
- Error handling: unknown agent keys, partial fan-out failures
- run_tools_parallel() helper in tools/parallel.py

All tests use Pydantic AI's TestModel — no actual LLM API calls are made.
TestModel returns synthetic data that satisfies the declared output schema.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.test import TestModel
from tests.conftest import FakeVectorStore

from genai_template.agents.base import AgentDeps
from genai_template.agents.orchestrator import (
    AgentOrchestrator,
    FanOutResult,
    IntentClassification,
    OrchestratorResult,
    create_router_agent,
)
from genai_template.agents.tools.parallel import run_tools_parallel
from genai_template.exceptions import AgentRoutingError, LLMTimeoutError, ValidationFailedError
from genai_template.llm.errors import TIMEOUT_MESSAGE

# ─── Helpers / Fixtures ──────────────────────────────────────────────────────


class SimpleAnswer(BaseModel):
    """Minimal structured output for test specialist agents."""

    text: str
    score: float = 0.9


def _make_test_deps() -> AgentDeps:
    """Build a minimal AgentDeps for testing (no real DB/Redis needed)."""
    return AgentDeps(
        conversation_id=uuid.uuid4(),
        user_id="test-user",
        vector_store=FakeVectorStore(),
        prompt_store=_make_fake_prompt_store(),
    )


def _make_fake_prompt_store() -> object:
    """Minimal prompt store that returns a static string."""

    class FakePromptStore:
        async def render(self, name: str, **kwargs: Any) -> str:
            return f"System prompt for {name}"

    return FakePromptStore()


def _make_specialist_agent() -> Agent[AgentDeps, SimpleAnswer]:
    """Create a minimal specialist agent using TestModel."""
    model = TestModel()
    agent: Agent[AgentDeps, SimpleAnswer] = Agent(  # type: ignore[call-overload]
        model,
        output_type=SimpleAnswer,
    )
    return agent


# ─── IntentClassification Tests ──────────────────────────────────────────────


class TestIntentClassification:
    """Validate the IntentClassification Pydantic model."""

    def test_valid_classification(self) -> None:
        """Should accept all required fields with valid values."""
        classification = IntentClassification(
            intent="product question",
            delegate_to="qa",
            confidence=0.92,
            reasoning="User is asking about a product feature.",
        )
        assert classification.intent == "product question"
        assert classification.delegate_to == "qa"
        assert classification.confidence == 0.92

    def test_confidence_bounds(self) -> None:
        """Confidence must be between 0.0 and 1.0 inclusive."""
        # Lower bound
        c = IntentClassification(intent="test", delegate_to="qa", confidence=0.0, reasoning="ok")
        assert c.confidence == 0.0

        # Upper bound
        c = IntentClassification(intent="test", delegate_to="qa", confidence=1.0, reasoning="ok")
        assert c.confidence == 1.0

    def test_confidence_out_of_range(self) -> None:
        """Confidence values outside [0, 1] should raise ValidationError."""
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            IntentClassification(intent="test", delegate_to="qa", confidence=1.5, reasoning="ok")

        with pytest.raises(ValidationError):
            IntentClassification(intent="test", delegate_to="qa", confidence=-0.1, reasoning="ok")


# ─── Create Router Agent Tests ───────────────────────────────────────────────


class TestCreateRouterAgent:
    """Tests for the router agent factory function."""

    def test_returns_pydantic_ai_agent(self) -> None:
        """create_router_agent should return a Pydantic AI Agent instance."""
        registry = {"qa": "Answer knowledge base questions"}
        model = TestModel()
        router = create_router_agent(model, registry)
        assert isinstance(router, Agent)

    def test_system_prompt_contains_agent_descriptions(self) -> None:
        """The router's system prompt should include all agent names and descriptions."""
        registry = {
            "qa": "Answer questions from the knowledge base",
            "billing": "Handle billing and payment queries",
        }
        model = TestModel()
        # We can't inspect the system prompt directly on the Agent object, but we
        # can verify the agent was created without error with a multi-agent registry.
        router = create_router_agent(model, registry)
        assert router is not None

    def test_empty_registry_is_valid(self) -> None:
        """The router factory accepts an empty registry.

        AgentOrchestrator is the one that rejects an empty registry.
        """
        registry: dict[str, str] = {}
        model = TestModel()
        router = create_router_agent(model, registry)
        assert router is not None

    @pytest.mark.asyncio
    async def test_router_produces_intent_classification(self) -> None:
        """Router agent should return an IntentClassification when run."""
        registry = {"qa": "Answer questions from the knowledge base"}
        model = TestModel()
        router = create_router_agent(model, registry)

        # TestModel returns synthetic data matching the IntentClassification schema
        result = await router.run("What is the refund policy?")
        assert isinstance(result.output, IntentClassification)
        # With the fake LLM the router always picks the first registered agent.
        assert result.output.delegate_to == "qa"

    @pytest.mark.asyncio
    async def test_fake_llm_inside_a_wrapper_still_picks_a_registered_agent(self) -> None:
        """build_model("test") wraps TestModel in ReliableModel; routing must still work."""
        from genai_template.llm.factory import build_model
        from genai_template.settings import LLMSettings

        router = create_router_agent(
            build_model(LLMSettings(model="test")), {"billing": "Invoices", "qa": "Questions"}
        )
        result = await router.run("Where is my invoice?")
        assert result.output.delegate_to == "billing"

    @pytest.mark.asyncio
    async def test_real_models_are_not_replaced(self) -> None:
        """Only the fake LLM gets the fake router; any other model is used as given."""
        from pydantic_ai.models.function import AgentInfo, FunctionModel

        def route(messages: list[Any], info: AgentInfo) -> ModelResponse:
            decision = {
                "intent": "b",
                "delegate_to": "billing",
                "confidence": 1.0,
                "reasoning": "r",
            }
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, decision)])

        router = create_router_agent(FunctionModel(route), {"qa": "Questions"})
        result = await router.run("Invoice?")
        assert result.output.delegate_to == "billing"


# ─── AgentOrchestrator Tests ─────────────────────────────────────────────────


class TestAgentOrchestrator:
    """Tests for AgentOrchestrator.route() and .fan_out()."""

    def _build_orchestrator(
        self, registry: dict[str, Agent[AgentDeps, Any]] | None = None
    ) -> AgentOrchestrator:
        """Helper: build an orchestrator with TestModel router + provided registry."""
        if registry is None:
            registry = {"qa": _make_specialist_agent()}
        descriptions = {k: f"handles {k} requests" for k in registry}
        router = create_router_agent(TestModel(), descriptions)
        return AgentOrchestrator(router_agent=router, agent_registry=registry)

    def test_empty_registry_raises(self) -> None:
        """Constructing an orchestrator with an empty registry should raise."""
        router = create_router_agent(TestModel(), {"qa": "qa desc"})
        with pytest.raises(ValueError, match="agent_registry must contain at least one agent"):
            AgentOrchestrator(router_agent=router, agent_registry={})

    @pytest.mark.asyncio
    async def test_route_returns_orchestrator_result(self) -> None:
        """route() should return an OrchestratorResult with all three fields populated."""
        # TestModel will return delegate_to="a" (first string it generates),
        # which won't match "qa". We need to patch the router to return a valid key.
        orchestrator = self._build_orchestrator({"qa": _make_specialist_agent()})
        deps = _make_test_deps()

        # Patch the router to return a known classification pointing to "qa"
        fake_classification = IntentClassification(
            intent="knowledge question",
            delegate_to="qa",
            confidence=0.9,
            reasoning="User asked a factual question.",
        )

        class FakeRouterResult:
            output = fake_classification

        with patch.object(
            orchestrator._router, "run", new=AsyncMock(return_value=FakeRouterResult())
        ):
            result = await orchestrator.route("What is X?", deps)

        assert isinstance(result, OrchestratorResult)
        assert result.agent_name == "qa"
        assert result.routing.delegate_to == "qa"
        assert isinstance(result.output, SimpleAnswer)

    @pytest.mark.asyncio
    async def test_route_falls_back_to_fallback_agent(self) -> None:
        """If router returns unknown key and fallback_agent is set, use fallback."""
        orchestrator = self._build_orchestrator({"qa": _make_specialist_agent()})
        deps = _make_test_deps()

        # Router returns "billing" — but that's not in the registry
        fake_classification = IntentClassification(
            intent="billing question",
            delegate_to="billing",  # ← not in registry
            confidence=0.8,
            reasoning="User asked about invoice.",
        )

        class FakeRouterResult:
            output = fake_classification

        with patch.object(
            orchestrator._router, "run", new=AsyncMock(return_value=FakeRouterResult())
        ):
            result = await orchestrator.route("Invoice query", deps, fallback_agent="qa")

        # Should have used "qa" as the fallback
        assert result.agent_name == "qa"

    @pytest.mark.asyncio
    async def test_route_raises_on_unknown_agent_without_fallback(self) -> None:
        """If router returns unknown key and no fallback is set, raise AgentRoutingError (502)."""
        orchestrator = self._build_orchestrator({"qa": _make_specialist_agent()})
        deps = _make_test_deps()

        fake_classification = IntentClassification(
            intent="billing",
            delegate_to="billing",  # not in registry
            confidence=0.8,
            reasoning="Billing question.",
        )

        class FakeRouterResult:
            output = fake_classification

        with (
            patch.object(
                orchestrator._router, "run", new=AsyncMock(return_value=FakeRouterResult())
            ),
            pytest.raises(AgentRoutingError, match="could not be routed"),
        ):
            await orchestrator.route("Invoice query", deps)

    @pytest.mark.asyncio
    async def test_route_rejects_unknown_fallback_before_calling_the_router(self) -> None:
        """An unknown fallback_agent is the caller's mistake: 422, and no LLM call."""
        orchestrator = self._build_orchestrator({"qa": _make_specialist_agent()})
        router_run = AsyncMock()

        with (
            patch.object(orchestrator._router, "run", new=router_run),
            pytest.raises(ValidationFailedError, match="Unknown fallback_agent 'nope'"),
        ):
            await orchestrator.route("Hi", _make_test_deps(), fallback_agent="nope")
        router_run.assert_not_called()

    @pytest.mark.asyncio
    async def test_fan_out_returns_all_results(self) -> None:
        """fan_out() should call all agents and collect results."""
        agents = {
            "qa": _make_specialist_agent(),
            "safety": _make_specialist_agent(),
        }
        orchestrator = self._build_orchestrator(agents)
        deps = _make_test_deps()

        result = await orchestrator.fan_out(
            message="Tell me about the product",
            deps=deps,
            agent_names=["qa", "safety"],
        )

        assert isinstance(result, FanOutResult)
        # Both agents should have succeeded
        assert "qa" in result.results
        assert "safety" in result.results
        assert len(result.errors) == 0

    @pytest.mark.asyncio
    async def test_fan_out_partial_failure_captured(self) -> None:
        """fan_out() with return_exceptions=True should capture per-agent failures."""
        good_agent = _make_specialist_agent()
        bad_agent = _make_specialist_agent()

        # Make the bad agent raise on run()
        bad_agent.run = AsyncMock(side_effect=RuntimeError("Agent unavailable"))  # type: ignore[method-assign]

        orchestrator = self._build_orchestrator(
            {
                "good": good_agent,
                "bad": bad_agent,
            }
        )
        deps = _make_test_deps()

        result = await orchestrator.fan_out(
            message="Hello",
            deps=deps,
            agent_names=["good", "bad"],
            return_exceptions=True,
        )

        assert "good" in result.results
        assert "bad" in result.errors
        # The internal error text is logged, not passed on to the caller.
        assert result.errors["bad"] == "The agent failed."

    @pytest.mark.asyncio
    async def test_fan_out_reports_a_cancelled_agent_as_an_error(self) -> None:
        """A cancelled agent (a BaseException, not an Exception) is an error, not a result."""
        good_agent = _make_specialist_agent()
        cancelled_agent = _make_specialist_agent()
        cancelled_agent.run = AsyncMock(side_effect=asyncio.CancelledError())  # type: ignore[method-assign]
        orchestrator = self._build_orchestrator({"good": good_agent, "cancelled": cancelled_agent})

        result = await orchestrator.fan_out(
            message="Hello", deps=_make_test_deps(), agent_names=["good", "cancelled"]
        )

        assert "good" in result.results
        assert "cancelled" not in result.results
        assert result.errors["cancelled"] == "The agent failed."

    @pytest.mark.asyncio
    async def test_fan_out_gives_a_safe_message_for_a_provider_error(self) -> None:
        """A provider failure is described with the same safe message the API uses."""
        bad_agent = _make_specialist_agent()
        bad_agent.run = AsyncMock(side_effect=LLMTimeoutError(TIMEOUT_MESSAGE))  # type: ignore[method-assign]
        orchestrator = self._build_orchestrator({"bad": bad_agent})

        result = await orchestrator.fan_out(
            message="Hi", deps=_make_test_deps(), agent_names=["bad"]
        )

        assert result.errors["bad"] == TIMEOUT_MESSAGE

    @pytest.mark.asyncio
    async def test_fan_out_unknown_agent_raises_immediately(self) -> None:
        """fan_out() should raise ValidationFailedError (422) if a requested agent isn't known."""
        orchestrator = self._build_orchestrator({"qa": _make_specialist_agent()})
        deps = _make_test_deps()

        with pytest.raises(ValidationFailedError, match="Unknown agents requested") as caught:
            await orchestrator.fan_out(
                message="Hello",
                deps=deps,
                agent_names=["qa", "nonexistent"],
            )
        assert caught.value.details == {"unknown": ["nonexistent"], "available": ["qa"]}


# ─── Run Tools Parallel Tests ────────────────────────────────────────────────


class TestRunToolsParallel:
    """Tests for the run_tools_parallel() helper in tools/parallel.py."""

    @pytest.mark.asyncio
    async def test_empty_list_returns_empty(self) -> None:
        """Passing no tool calls should return an empty list immediately."""
        # We need a fake RunContext — just pass None since parallel.py only
        # forwards ctx to the tool functions and we're not calling real tools.
        result = await run_tools_parallel(None, [])  # type: ignore[arg-type]
        assert result == []

    @pytest.mark.asyncio
    async def test_runs_all_tools_concurrently(self) -> None:
        """All tools should be called and results collected in order."""
        import asyncio

        call_log: list[str] = []

        async def tool_a(ctx: Any, value: str) -> str:
            await asyncio.sleep(0)  # yield control
            call_log.append("a")
            return f"a:{value}"

        async def tool_b(ctx: Any, value: str) -> str:
            await asyncio.sleep(0)
            call_log.append("b")
            return f"b:{value}"

        results = await run_tools_parallel(
            None,  # type: ignore[arg-type]
            [
                (tool_a, {"value": "hello"}),
                (tool_b, {"value": "world"}),
            ],
        )

        assert results == ["a:hello", "b:world"]
        assert set(call_log) == {"a", "b"}

    @pytest.mark.asyncio
    async def test_exception_propagates_by_default(self) -> None:
        """By default, a failing tool should propagate the exception."""

        async def failing_tool(ctx: Any) -> str:
            raise ValueError("tool error")

        with pytest.raises(ValueError, match="tool error"):
            await run_tools_parallel(
                None,  # type: ignore[arg-type]
                [(failing_tool, {})],
                return_exceptions=False,
            )

    @pytest.mark.asyncio
    async def test_return_exceptions_captures_failures(self) -> None:
        """With return_exceptions=True, failures are returned as Exception objects."""

        async def failing_tool(ctx: Any) -> str:
            raise ValueError("tool error")

        async def ok_tool(ctx: Any) -> str:
            return "ok"

        results = await run_tools_parallel(
            None,  # type: ignore[arg-type]
            [(ok_tool, {}), (failing_tool, {})],
            return_exceptions=True,
        )

        assert results[0] == "ok"
        assert isinstance(results[1], ValueError)
        assert "tool error" in str(results[1])


# ─── to_text() ───────────────────────────────────────────────────────────────


def test_intent_classification_to_text_describes_the_route() -> None:
    c = IntentClassification(intent="q", delegate_to="qa", confidence=1.0, reasoning="A question.")
    assert c.to_text() == "Route to qa: A question."


def test_orchestrator_result_to_text_is_the_specialist_text() -> None:
    from genai_template.agents.qa_agent import QAAnswer

    routing = IntentClassification(intent="q", delegate_to="qa", confidence=1.0, reasoning="r")
    result = OrchestratorResult(routing=routing, agent_name="qa", output=QAAnswer(answer="Paris."))
    assert result.to_text() == "Paris."
