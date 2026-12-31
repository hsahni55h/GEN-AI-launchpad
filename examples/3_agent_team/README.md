# Demo 3: a team of agents

## What it shows

An agent is an AI that can call tools (small Python functions) to get its
work done. This project can run several agents together in two ways:

- **Orchestrate** (`/chat/orchestrate`): a router agent reads the message and
  picks the one specialist agent best suited to it. You get back who was
  picked, why, and that agent's answer.
- **Fan-out** (`/chat/fan-out`): the same message goes to several agents at
  the same time, and you get all their answers together, for example a
  helper agent and a safety checker side by side.

The app ships with one agent, `qa` (questions and answers over your
documents), so the router can only pick `qa` for now. The last step asks for
a `translator` agent that doesn't exist yet, to show the clear error you get.
[Demo 5](../5_build_your_own_agent/README.md) shows how to add one.

## Run it

```bash
make demo                                      # terminal 1
uv run python examples/3_agent_team/run.py     # terminal 2
```

## What you'll see

With the fake AI, the router always picks the first registered agent (`qa`)
and says so in its reason, and the answers are the placeholder `a`:

```text
== 1. Orchestrate: a router agent picks the right specialist ==
You:    What does our refund policy say?
Router: send to 'qa' (intent: demo,
        confidence 1.0) because: Fake LLM: always picks the first agent, 'qa'.
qa: a

You:    Write me a haiku about Mondays
Router: send to 'qa' (intent: demo,
        confidence 1.0) because: Fake LLM: always picks the first agent, 'qa'.
qa: a

== 2. Fan-out: several agents answer the same message at once ==
qa: a

== 3. Asking for an agent that does not exist ==
HTTP 422: Unknown agents requested: translator. Available: qa.
Add your own agent with examples/5_build_your_own_agent.
```

With a real AI, the router writes its own intent, confidence and reason (for
example a lower confidence for the haiku, since no agent writes poems), and
`qa` writes real answers.

If a real router names an agent that isn't registered, the request fails
with HTTP 502. Send `"fallback_agent": "qa"` in the request body to use that
agent instead.

## Use a real AI

Stop `make demo` (Ctrl+C) and start it again with a model:

```bash
LLM__MODEL=openai:gpt-4o-mini LLM__API_KEY=sk-... make demo          # OpenAI
LLM__MODEL=openai:llama3.2 LLM__BASE_URL=http://localhost:11434/v1 make demo   # local Ollama
```

See [demo 1](../1_chatbot/README.md#use-a-real-ai) for Claude and more.

## Files that make it work

- [agents/orchestrator.py](../../src/genai_template/agents/orchestrator.py):
  the router agent, and running one agent or many at once.
- [services/orchestrate_service.py](../../src/genai_template/services/orchestrate_service.py):
  loads the conversation, runs the agents and saves the result.
- [api/v1/chat.py](../../src/genai_template/api/v1/chat.py): the
  `/chat/orchestrate` and `/chat/fan-out` endpoints.
- [containers.py](../../src/genai_template/containers.py): the list of agents
  (the "agent registry") the router can choose from.
