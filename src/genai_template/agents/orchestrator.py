"""Multi-agent orchestrator: pick the right agent, or run several at once.

What it is:
    Two ways to use more than one agent:
    - route(): a small "router" agent reads the message and picks ONE
      specialist agent to answer it (for example "qa" or "billing").
    - fan_out(): send the same message to SEVERAL agents at the same time
      and collect every answer (for example a summary and a safety check).
    The router has no tools and needs no AgentDeps, so routing is one quick
    LLM call. The orchestrator keeps no state; conversations are stored by
    OrchestrateService.

When to use it:
    route() when each message belongs to exactly one specialist. fan_out()
    when you need several independent answers. With only one agent, call it
    directly (ChatService) and skip the extra router call.

How to use it:
    router = create_router_agent(model, {"qa": "Answer questions from the knowledge base"})
    orchestrator = AgentOrchestrator(router, {"qa": qa_agent})
    result = await orchestrator.route("What is our refund policy?", deps)
    print(result.agent_name, result.to_text())

How to change it:
    To add a specialist agent, follow the steps in the top docstring of
    containers.py. To use a cheaper model for routing, pass it to
    create_router_agent() there.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel

from genai_template.agents.base import output_text
from genai_template.exceptions import AgentRoutingError, ValidationFailedError
from genai_template.llm.errors import to_app_error
from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models import Model

    from genai_template.agents.base import AgentDeps

logger = get_logger(__name__)


class IntentClassification(BaseModel):
    """The router's decision: which agent should answer, and why.

    All fields are required, so the LLM must always fill them in. Add fields
    if you need more from the router, for example:
        language: str = Field(description="Detected user language (ISO 639-1)")
    """

    intent: str = Field(description="The classified intent label, e.g. 'qa', 'billing', 'support'")
    delegate_to: str = Field(
        description="Key of the specialist agent to invoke (must match a key in the registry)"
    )
    confidence: float = Field(
        description="Router's confidence in this classification (0.0 = unsure, 1.0 = certain)",
        ge=0.0,
        le=1.0,
    )
    reasoning: str = Field(
        description="One-sentence explanation of why this intent was chosen — useful for debugging"
    )

    def to_text(self) -> str:
        """Describe the routing decision in one line (see agents/base.py TextOutput)."""
        return f"Route to {self.delegate_to}: {self.reasoning}"


class OrchestratorResult(BaseModel):
    """What route() returns: the router's decision plus the specialist's answer.

    `output` is typed Any because each agent returns its own type (QAAnswer
    for "qa", ...). Check `agent_name` before using its fields, or just call
    to_text() for the reply text.
    """

    routing: IntentClassification = Field(description="The router's classification decision")
    agent_name: str = Field(description="The specialist agent that handled the request")
    output: Any = Field(description="The specialist agent's structured output")

    def to_text(self) -> str:
        """Return the specialist's reply text (see agents/base.py TextOutput)."""
        return output_text(self.output)


class FanOutResult(BaseModel):
    """What fan_out() returns: each agent's answer or error, keyed by agent name.

    One agent failing does not hide the others' answers: successes go in
    `results`, failures in `errors`.
    """

    results: dict[str, Any] = Field(description="Successful results, keyed by agent name")
    errors: dict[str, str] = Field(
        default_factory=dict,
        description="Errors keyed by agent name (only populated on partial failures)",
    )


def create_router_agent(
    model: Model[Any],
    agent_registry: dict[str, str],
) -> Agent[None, IntentClassification]:
    """Build the router agent, which picks one specialist agent for each message.

    Its instructions are built from `agent_registry`, so they always list
    exactly the agents you registered. It has no tools, to keep this extra
    LLM call (made before every routed answer) quick. With the fake LLM
    (LLM__MODEL=test) it always picks the first registered agent.

    Args:
        model: The LLM to use. Can be a cheaper, faster one than the
            specialists use.
        agent_registry: Agent name -> one-line description of what it
            handles. The LLM reads these to decide, so make them clear, e.g.
            {"qa": "Answer questions from the knowledge base"}.

    Returns:
        The router agent. Run it without deps; it needs none.

    Example:
        router = create_router_agent(model, {"qa": "Answer questions", "billing": "Invoices"})
    """
    # Built from the registry, so adding an agent needs no prompt edits.
    agent_descriptions = "\n".join(
        f"  - {name}: {description}" for name, description in agent_registry.items()
    )
    valid_keys = ", ".join(f'"{k}"' for k in agent_registry)

    system_prompt = f"""You are a routing agent responsible for classifying user messages and
delegating them to the most appropriate specialist agent.

Available specialist agents:
{agent_descriptions}

Rules:
1. Choose exactly ONE agent from the list above.
2. Set `delegate_to` to the agent's exact key name (one of: {valid_keys}).
3. Set `intent` to a short label describing what the user wants (e.g. "product question").
4. Set `confidence` between 0.0 and 1.0. Use < 0.5 if the request is ambiguous.
5. Set `reasoning` to one sentence explaining your choice.
6. When in doubt, prefer the agent whose description best matches the user's need.

You must always return a valid classification — never refuse to route.
"""

    # instructions= (not system_prompt=) so the rules are sent on every run,
    # even when earlier messages of the conversation are passed in.
    router_agent: Agent[None, IntentClassification] = Agent(
        _fake_router_model(model, agent_registry) or model,
        output_type=IntentClassification,
        instructions=system_prompt,
        tool_retries=2,
        output_retries=2,
    )

    logger.info("Router agent created", registered_agents=list(agent_registry.keys()))
    return router_agent


def _fake_router_model(model: Model[Any], agent_registry: dict[str, str]) -> Model[Any] | None:
    """Return a fake router model that picks a real agent, if `model` is the fake LLM.

    With LLM__MODEL=test (`make demo`, tests), the fake model fills every text
    field with "a", so the router would name an agent "a" that doesn't exist
    and /chat/orchestrate would fail. This fake always picks the first
    registered agent instead. For a real LLM it returns None (no change).
    """
    inner = model
    while isinstance(inner, WrapperModel):
        inner = inner.wrapped
    if not isinstance(inner, TestModel) or not agent_registry:
        return None
    first_agent = next(iter(agent_registry))
    return TestModel(
        custom_output_args={
            "intent": "demo",
            "delegate_to": first_agent,
            "confidence": 1.0,
            "reasoning": f"Fake LLM: always picks the first agent, '{first_agent}'.",
        }
    )


class AgentOrchestrator:
    """Send each message to the right specialist agent, or to several at once.

    It keeps no state, so containers.py creates one and shares it across all
    requests. For one agent to hand work to another, you could add an
    `orchestrator` field to AgentDeps and call route() from inside a tool.

    Example:
        orchestrator = AgentOrchestrator(router, {"qa": qa_agent})
        result = await orchestrator.route("What is X?", deps)
        both = await orchestrator.fan_out("Summarise this", deps, ["summariser", "safety"])
    """

    def __init__(
        self,
        router_agent: Agent[None, IntentClassification],
        agent_registry: dict[str, Agent[AgentDeps, Any]],
    ) -> None:
        """Keep the router and the specialist agents.

        Args:
            router_agent: The agent from create_router_agent().
            agent_registry: Agent name -> agent. Use the same names you gave
                create_router_agent().

        Raises:
            ValueError: `agent_registry` is empty.
        """
        if not agent_registry:
            raise ValueError("agent_registry must contain at least one agent")
        self._router = router_agent
        self._agents = agent_registry

    async def route(
        self,
        message: str,
        deps: AgentDeps,
        message_history: list[ModelMessage] | None = None,
        *,
        router_history: list[ModelMessage] | None = None,
        fallback_agent: str | None = None,
    ) -> OrchestratorResult:
        """Let the router pick one specialist agent, then run it on the message.

        Args:
            message: The user's message.
            deps: The AgentDeps built by the service, given to the specialist.
            message_history: Earlier messages, given to the specialist. Use
                text-only history (ConversationManager.load(...,
                text_only=True)): turns may have been answered by other
                agents with other tools.
            router_history: Earlier messages for the router, so it can route
                follow-ups like "tell me more". Text only, for the same
                reason. If left out, the router sees no history.
            fallback_agent: Agent to use if the router names an agent that
                does not exist. Usually your most general agent, e.g. "qa".

        Returns:
            The routing decision, the chosen agent's name and its output.

        Raises:
            ValidationFailedError: `fallback_agent` is not a known agent (422).
            AgentRoutingError: The router named an unknown agent and there is
                no fallback (502).

        Example:
            result = await orchestrator.route("Where is my invoice?", deps, fallback_agent="qa")
        """
        # Check the caller's input before paying for an LLM call.
        if fallback_agent and fallback_agent not in self._agents:
            raise ValidationFailedError(
                f"Unknown fallback_agent '{fallback_agent}'.",
                details={"unknown": [fallback_agent], "available": list(self._agents)},
            )

        # The router needs no deps.
        logger.info("Routing message", preview=message[:80])
        routing_result = await self._router.run(message, message_history=router_history or [])
        classification = routing_result.output

        logger.info(
            "Intent classified",
            intent=classification.intent,
            delegate_to=classification.delegate_to,
            confidence=classification.confidence,
            reasoning=classification.reasoning,
        )

        agent_name = classification.delegate_to
        if agent_name not in self._agents:
            if fallback_agent:
                logger.warning(
                    "Unknown agent key — using fallback",
                    requested=agent_name,
                    fallback=fallback_agent,
                )
                agent_name = fallback_agent
            else:
                # The router (an LLM) gave a bad answer: not the caller's
                # fault, so 502, and the details go to the log only.
                logger.error(
                    "Router returned an unknown agent",
                    requested=agent_name,
                    available=list(self._agents),
                    hint="Set fallback_agent to handle this gracefully.",
                )
                raise AgentRoutingError(
                    "The request could not be routed to an agent. Please try again."
                )

        target_agent = self._agents[agent_name]
        agent_result = await target_agent.run(
            message,
            deps=deps,
            message_history=message_history or [],
        )

        logger.info(
            "Specialist agent completed",
            agent=agent_name,
        )

        return OrchestratorResult(
            routing=classification,
            agent_name=agent_name,
            output=agent_result.output,
        )

    async def fan_out(
        self,
        message: str,
        deps: AgentDeps,
        agent_names: list[str],
        message_history: list[ModelMessage] | None = None,
        *,
        return_exceptions: bool = True,
    ) -> FanOutResult:
        """Send the same message to several agents at the same time.

        Args:
            message: The user's message, given to every agent.
            deps: One AgentDeps shared by all agents.
            agent_names: Names of the agents to run.
            message_history: Earlier messages, the same for every agent. Use
                text-only history (see route()).
            return_exceptions: If True (default), a failing agent's error goes
                in FanOutResult.errors and the others still return. If False,
                the first error is raised.

        Returns:
            Successful outputs in `results`; failures in `errors` as short,
            safe messages (the full error is logged).

        Raises:
            ValidationFailedError: A name in `agent_names` is unknown (422).

        Example:
            result = await orchestrator.fan_out(message, deps, ["summariser", "safety_checker"])
            summary = result.results.get("summariser")
        """
        # Check the names before paying for any LLM call.
        unknown = [name for name in agent_names if name not in self._agents]
        if unknown:
            raise ValidationFailedError(
                f"Unknown agents requested: {', '.join(unknown)}. "
                f"Available: {', '.join(self._agents)}.",
                details={"unknown": unknown, "available": list(self._agents)},
            )

        logger.info("Fan-out dispatch", agents=agent_names, preview=message[:80])

        async def _run_one(name: str) -> tuple[str, Any]:
            """Run one agent and return (name, output)."""
            agent = self._agents[name]
            result = await agent.run(
                message,
                deps=deps,
                message_history=message_history or [],
            )
            return name, result.output

        tasks = [_run_one(name) for name in agent_names]
        raw_results = await asyncio.gather(*tasks, return_exceptions=return_exceptions)

        results: dict[str, Any] = {}
        errors: dict[str, str] = {}

        for name, raw in zip(agent_names, raw_results, strict=True):
            if isinstance(raw, BaseException):
                # Give the caller a safe, short message; the real error is logged.
                app_error = to_app_error(raw) if isinstance(raw, Exception) else None
                errors[name] = str(app_error) if app_error else "The agent failed."
                logger.error("Fan-out agent failed", agent=name, error=repr(raw))
            else:
                _, output = raw
                results[name] = output

        logger.info(
            "Fan-out completed",
            succeeded=list(results.keys()),
            failed=list(errors.keys()),
        )

        return FanOutResult(results=results, errors=errors)
