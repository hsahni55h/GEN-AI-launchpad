"""Multi-agent orchestrator — router agent + fan-out parallel execution.

This module implements the multi-agent orchestration layer on top of Pydantic AI.
It provides two main patterns:

Pattern 1 — Route (single winner):
    A router agent classifies the user's intent and delegates to exactly one
    specialist agent. Use this when intents are mutually exclusive (e.g., "is
    this a billing question or a technical question?").

Pattern 2 — Fan-out (parallel dispatch):
    The orchestrator broadcasts the same message to multiple agents simultaneously
    and collects all their results. Use this when you want diverse perspectives or
    when results from multiple domains are all needed (e.g., run a safety check
    AND a quality check in parallel).

─────────────────────────────────────────────────────────────────────────────
HOW TO ADD A NEW SPECIALIST AGENT
─────────────────────────────────────────────────────────────────────────────
1. Create your agent file, e.g. src/genai_template/agents/my_agent.py
   (copy qa_agent.py as a template)

2. Register it in containers.py under the _AGENT_REGISTRY dict:

       _AGENT_REGISTRY = {
           "qa":        "Answer questions from the knowledge base",
           "my_intent": "Handle requests about <your domain>",
       }

3. Add your agent singleton and wire it into orchestrate_service in
   containers.py (see the comments there).

4. That's it — the router's system prompt is rebuilt automatically from
   the registry, so the router will learn about the new intent.

─────────────────────────────────────────────────────────────────────────────
DESIGN DECISIONS
─────────────────────────────────────────────────────────────────────────────
- The router agent has NO tools and NO AgentDeps — it only needs the user
  message and the list of intents. This keeps latency low (no DB or vector
  store calls during routing).
- Specialist agents receive the full AgentDeps so they can access memory,
  the vector store, and any other resource they need.
- The orchestrator is intentionally stateless — all session state lives in
  ConversationManager (via OrchestrateService), not here.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from genai_template.observability.logging import get_logger

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from genai_template.agents.base import AgentDeps

logger = get_logger(__name__)


# ─── Routing Models ──────────────────────────────────────────────────────────


class IntentClassification(BaseModel):
    """Structured output from the router agent.

    The router LLM produces this object to communicate its routing decision.
    All fields are required so downstream code never has to guess.

    Extend this model if you need extra routing metadata, e.g.:
        language: str = Field(description="Detected user language (ISO 639-1)")
        urgency: Literal["low", "medium", "high"] = "medium"
    """

    intent: str = Field(
        description="The classified intent label, e.g. 'qa', 'billing', 'support'"
    )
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


class OrchestratorResult(BaseModel):
    """Combines the routing decision with the specialist agent's response.

    Returned by AgentOrchestrator.route().  Callers can inspect routing to
    understand why a particular agent was chosen, or just use output directly.

    The `output` field is typed as Any because different specialist agents
    return different structured types (QAAnswer, BillingResult, etc.).
    You can cast it in the caller once you know the agent name:

        result = await orchestrator.route(message, deps)
        if result.routing.intent == "qa":
            answer: QAAnswer = result.output  # type: ignore[assignment]
    """

    routing: IntentClassification = Field(description="The router's classification decision")
    agent_name: str = Field(description="The specialist agent that handled the request")
    output: Any = Field(description="The specialist agent's structured output")


class FanOutResult(BaseModel):
    """Holds results from a fan-out dispatch to multiple agents.

    Returned by AgentOrchestrator.fan_out().

    Results are stored in a dict keyed by agent name for easy lookup:
        fan_result = await orchestrator.fan_out(message, deps, ["qa", "safety"])
        qa_out = fan_result.results["qa"]
        safety_out = fan_result.results["safety"]

    Errors are captured per-agent so one failure doesn't mask other results.
    """

    results: dict[str, Any] = Field(
        description="Successful results, keyed by agent name"
    )
    errors: dict[str, str] = Field(
        default_factory=dict,
        description="Errors keyed by agent name (only populated on partial failures)",
    )


# ─── Router Agent Factory ────────────────────────────────────────────────────


def create_router_agent(
    model: Model[Any],
    agent_registry: dict[str, str],
) -> Agent[None, IntentClassification]:
    """Build the router agent with a dynamic system prompt derived from the registry.

    The router is a lightweight LLM call with no tools — it only classifies the
    intent and picks a target agent. Low latency is important here because this
    call is on the critical path before every routed request.

    Args:
        model: The LLM model to use (same one used by specialist agents is fine,
               or swap to a cheaper/faster model for routing).
        agent_registry: Mapping of agent_name → short capability description.
            These descriptions are injected directly into the router's system
            prompt so the LLM knows what each agent can handle.
            Example:
                {
                    "qa": "Answer questions from the knowledge base",
                    "billing": "Handle billing, invoices, and payment questions",
                }

    Returns:
        A Pydantic AI Agent[None, IntentClassification].  Pass None as deps when
        running it; it doesn't need database or vector-store access.

    To swap to a cheaper model for routing:
        fast_model = OpenAIModel("gpt-4o-mini", provider=...)
        router = create_router_agent(fast_model, registry)
    """
    # Build the agent list section of the system prompt dynamically so it
    # always stays in sync with the registry — no manual prompt updates needed
    # when you add a new agent.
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

    router_agent: Agent[None, IntentClassification] = Agent(  # type: ignore[call-overload]
        model,
        output_type=IntentClassification,
        system_prompt=system_prompt,
        retries=2,
    )

    logger.info("Router agent created", registered_agents=list(agent_registry.keys()))
    return router_agent


# ─── Orchestrator ────────────────────────────────────────────────────────────


class AgentOrchestrator:
    """Routes messages to specialist agents and supports parallel fan-out.

    Instantiate once and reuse across requests (it's stateless).  Wire it as a
    Singleton in containers.py.

    Typical usage (single-route):
        orchestrator = AgentOrchestrator(router, {"qa": qa_agent})
        result = await orchestrator.route("What is X?", deps)
        print(result.output.answer)   # QAAnswer.answer

    Typical usage (fan-out):
        result = await orchestrator.fan_out(
            "Summarise this document",
            deps,
            agent_names=["summariser", "safety_checker"],
        )
        summary = result.results["summariser"]
        safety  = result.results["safety_checker"]

    To add handoff between agents (agent A deciding to call agent B):
        Inside your specialist agent's tool, inject the orchestrator via AgentDeps
        (add an `orchestrator` field to AgentDeps) and call orchestrator.route()
        from within the tool.  See agents/base.py for how to extend AgentDeps.
    """

    def __init__(
        self,
        router_agent: Agent[None, IntentClassification],
        agent_registry: dict[str, Agent[AgentDeps, Any]],
    ) -> None:
        """
        Args:
            router_agent: The classification agent produced by create_router_agent().
            agent_registry: Mapping of agent_name → specialist Agent instance.
                Must contain at least one agent.  Keys must match the names used
                when building the router (same keys as the description dict).
        """
        if not agent_registry:
            raise ValueError("agent_registry must contain at least one agent")
        self._router = router_agent
        self._agents = agent_registry

    # ─── Route ───────────────────────────────────────────────────────────────

    async def route(
        self,
        message: str,
        deps: AgentDeps,
        message_history: list[Any] | None = None,
        *,
        fallback_agent: str | None = None,
    ) -> OrchestratorResult:
        """Classify the message and delegate to a single specialist agent.

        Steps:
          1. Run the router agent (cheap, no tools) to get IntentClassification.
          2. Look up the target agent in the registry.
          3. Run the target agent with full AgentDeps and message history.
          4. Return OrchestratorResult wrapping both.

        Args:
            message: The user's message.
            deps: AgentDeps built by the service layer (includes conversation_id,
                  vector_store, prompt_store, etc.).
            message_history: Previous messages in this conversation (for context).
            fallback_agent: Name of the agent to use if the router returns a
                `delegate_to` key that isn't in the registry.  If None and the
                key is missing, a ValueError is raised.  Recommended: set this
                to your most general-purpose agent name.

        Returns:
            OrchestratorResult with the routing decision and the agent's output.

        Raises:
            ValueError: If the router selects an unknown agent and no fallback
                is configured.
        """
        # Step 1 — Classify intent (router has no deps, pass None)
        logger.info("Routing message", preview=message[:80])
        routing_result = await self._router.run(message)
        classification = routing_result.output

        logger.info(
            "Intent classified",
            intent=classification.intent,
            delegate_to=classification.delegate_to,
            confidence=classification.confidence,
            reasoning=classification.reasoning,
        )

        # Step 2 — Resolve target agent
        agent_name = classification.delegate_to
        if agent_name not in self._agents:
            if fallback_agent and fallback_agent in self._agents:
                logger.warning(
                    "Unknown agent key — using fallback",
                    requested=agent_name,
                    fallback=fallback_agent,
                )
                agent_name = fallback_agent
            else:
                raise ValueError(
                    f"Router returned unknown agent '{agent_name}'. "
                    f"Available: {list(self._agents.keys())}. "
                    f"Set fallback_agent to handle this gracefully."
                )

        # Step 3 — Run specialist agent
        target_agent = self._agents[agent_name]
        agent_result = await target_agent.run(
            message,
            deps=deps,
            message_history=message_history or [],  # type: ignore[arg-type]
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

    # ─── Fan-out ─────────────────────────────────────────────────────────────

    async def fan_out(
        self,
        message: str,
        deps: AgentDeps,
        agent_names: list[str],
        message_history: list[Any] | None = None,
        *,
        return_exceptions: bool = True,
    ) -> FanOutResult:
        """Dispatch the same message to multiple agents in parallel.

        All agents run concurrently via asyncio.gather.  This is useful when
        you need results from multiple independent agents simultaneously (e.g.,
        run a summariser AND a sentiment-analyser at the same time).

        Args:
            message: The user's message, broadcast to all agents.
            deps: Shared AgentDeps — same deps object is passed to every agent.
                  If agents need different deps, build separate AgentDeps
                  objects and call route() independently instead.
            agent_names: List of agent keys to invoke.  All must exist in the
                registry unless return_exceptions=True.
            message_history: Shared conversation history (all agents get the
                same history).
            return_exceptions: If True (default), a failed agent's error is
                captured in FanOutResult.errors instead of raising.  Set False
                to propagate the first exception immediately.

        Returns:
            FanOutResult with results dict (successes) and errors dict (failures).

        Example — run safety + summarisation in parallel:
            result = await orchestrator.fan_out(
                message="Summarise this article: ...",
                deps=deps,
                agent_names=["summariser", "safety_checker"],
            )
            if "safety_checker" in result.errors:
                raise HTTPException(500, "Safety check failed")
            summary = result.results["summariser"]
        """
        # Validate all requested agents exist up front
        unknown = [name for name in agent_names if name not in self._agents]
        if unknown:
            raise ValueError(
                f"Unknown agents requested for fan-out: {unknown}. "
                f"Available: {list(self._agents.keys())}"
            )

        logger.info("Fan-out dispatch", agents=agent_names, preview=message[:80])

        # Build coroutines for all agents
        async def _run_one(name: str) -> tuple[str, Any]:
            """Run a single agent and return (name, output) tuple."""
            agent = self._agents[name]
            result = await agent.run(
                message,
                deps=deps,
                message_history=message_history or [],  # type: ignore[arg-type]
            )
            return name, result.output

        # Run all agents concurrently
        tasks = [_run_one(name) for name in agent_names]
        raw_results = await asyncio.gather(*tasks, return_exceptions=return_exceptions)

        # Separate successes from failures
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}

        for name, raw in zip(agent_names, raw_results):
            if isinstance(raw, Exception):
                errors[name] = str(raw)
                logger.error("Fan-out agent failed", agent=name, error=str(raw))
            else:
                # raw is a (name, output) tuple from _run_one
                _, output = raw
                results[name] = output

        logger.info(
            "Fan-out completed",
            succeeded=list(results.keys()),
            failed=list(errors.keys()),
        )

        return FanOutResult(results=results, errors=errors)
