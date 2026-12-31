# Agents

The LLM-powered workers that answer the user, plus a router that picks the
right one.

## What it is

An **agent** is an LLM plus instructions and **tools** (functions the LLM may
decide to call, such as a knowledge-base search). Agents are built with
pydantic-ai.

- **QA agent** (`qa_agent.py`): answers questions from the knowledge base and
  returns a `QAAnswer` (answer, citations, confidence). Copy it to make your own.
- **Orchestrator** (`orchestrator.py`): `route()` lets a small **router** agent
  pick ONE specialist agent for a message; `fan_out()` sends the same message
  to SEVERAL agents at once and collects every answer.
- **AgentDeps** (`base.py`): what every agent gets while it runs (conversation
  id, user, vector store, prompt store), available in tools as `ctx.deps`.
  Every agent output has a `to_text()` method that gives the reply text.

Agents don't load or save conversations; the [services](../services/README.md)
do that around them.

## When to use it

- One agent answers everything: `POST /api/v1/chat` and `/api/v1/chat/stream`
  use the QA agent directly.
- Each message belongs to one specialist: `POST /api/v1/chat/orchestrate`
  uses `route()`.
- You want several independent answers: `POST /api/v1/chat/fan-out` uses
  `fan_out()`.

With only one agent, skip the router: it costs an extra LLM call per message.

## How to use it

The app builds agents in [`containers.py`](../containers.py). In code:

```python
import uuid
from genai_template.agents.base import AgentDeps, output_text

agent = container.qa_agent()
deps = AgentDeps(
    conversation_id=uuid.uuid4(),
    user_id="alice",
    vector_store=container.vector_store(),
    prompt_store=container.prompt_store(),
)
result = await agent.run("What is our refund policy?", deps=deps)
print(output_text(result.output), result.output.citations)

result = await container.orchestrator().route("Refund rules?", deps, fallback_agent="qa")
print(result.agent_name, result.to_text())
```

Settings that matter: `LLM__MODEL` (e.g. `openai:gpt-4o-mini`; every agent
shares it, see [LLM](../llm/README.md)), `VECTOR_STORE__SEARCH_TOP_K` (the
most results the search tool may return), and `MCP__ENABLED` /
`MCP__CLIENT_SERVERS` to give the QA agent tools from outside servers (see
[MCP](../mcp/README.md)). The QA agent's instructions live in
[`prompts/system/qa_agent.yaml`](../../../prompts/system/qa_agent.yaml) (see
[prompts](../prompts/README.md)).

## How to swap or extend it

**Add a specialist agent** (e.g. "billing"). The authoritative steps are in the
top docstring of [`containers.py`](../containers.py); in short:

1. Copy `qa_agent.py` to `agents/billing_agent.py`: an output model with a
   `to_text()` method, and `create_billing_agent(model, mcp_servers=None)`.
2. Copy `prompts/system/qa_agent.yaml` to `billing_agent.yaml`; load it with
   `ctx.deps.prompt_store.render("system/billing_agent")`.
3. In `containers.py` (search for "STEP"): add a one-sentence description to
   `_AGENT_REGISTRY_DESCRIPTIONS`, add
   `billing_agent = providers.Singleton(create_billing_agent, model=llm_model)`,
   and add `billing=billing_agent` to `_agent_registry` with the same key.

The router, orchestrator and API read the registry, so nothing else changes.

**Add a tool:** write an async function in `tools/` that takes
`RunContext[AgentDeps]` first and returns text (see `tools/retrieval.py`),
then register it with `agent.tool(your_function)`. Its docstring is sent to
the LLM as the tool description. To run several lookups at once inside one
tool, use `run_tools_parallel()` from `tools/parallel.py`.

**Give agents something new** (e.g. a database session): add a field to
`AgentDeps` and fill it in the services' `_prepare()` methods.

## Files in this folder

| File | What it does |
|---|---|
| `base.py` | `AgentDeps`, the `TextOutput` rule (`to_text()`) and `output_text()`. |
| `qa_agent.py` | The example QA agent: `create_qa_agent()`, `QAAnswer` and `Citation`. |
| `orchestrator.py` | `create_router_agent()` and `AgentOrchestrator` with `route()` and `fan_out()`. |
| `tools/` | Functions agents can call: `search_knowledge_base` (`retrieval.py`) and `run_tools_parallel` (`parallel.py`). |
| `__init__.py` | Marks the folder as a package and lists the files above. |
