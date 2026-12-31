# LLM

Builds the AI model every agent talks to, and makes each call to it reliable.

## What it is

The one place that decides which LLM (large language model) the app uses. You
pick it with a single setting, `LLM__MODEL="<provider>:<model name>"`, the
same model string pydantic-ai (the agent library we use) understands. Any
provider pydantic-ai supports works: OpenAI, Azure OpenAI, Anthropic, Google,
Bedrock, Groq, or a local OpenAI-compatible server such as Ollama.

The model you get back is wrapped in a **`ReliableModel`**. On every call it:

- stops waiting after `LLM__TIMEOUT` seconds,
- retries temporary failures (timeouts, network errors, HTTP 408, 429, 5xx) up
  to `LLM__MAX_RETRIES` times, waiting a little longer each time,
- turns what still fails into the app's own errors, so the API answers 429
  (too busy), 504 (too slow) or 502 (provider error) instead of a generic 500.

So agents need no `try/except` or retry code of their own.

## When to use it

You rarely call it yourself: `containers.py` builds the model once at startup
(`llm_model`) and hands it to every agent, so a missing key stops the app at
once with a clear message. Use this folder when you change provider, tune
timeouts and retries, or want the same retry and error handling for other
calls (`retry_policy`, `to_app_error`).

## How to use it

Choose the model in `.env`:

```bash
LLM__MODEL=openai:gpt-4o-mini       # "test" = offline fake model, no key (make demo, tests)
LLM__API_KEY=sk-...                 # empty = the provider's usual variable, e.g. OPENAI_API_KEY
LLM__TEMPERATURE=0.2
LLM__TIMEOUT=60                     # seconds per try
LLM__MAX_RETRIES=3
```

`containers.py` builds it once and passes it to each agent
(`llm_model = providers.Singleton(build_model, settings=settings.provided.llm)`).
In your own script you can do the same by hand:

```python
from pydantic_ai import Agent

from genai_template.llm.factory import build_model
from genai_template.settings import get_settings

model = build_model(get_settings().llm)
agent = Agent(model, instructions="Answer briefly.")
result = await agent.run("What is RAG?")
print(result.output)
```

`.env.example` lists ready-made settings for each provider (Azure also needs
`LLM__AZURE_ENDPOINT`; a local server needs `LLM__BASE_URL`).

## How to swap or extend it

- **Another provider:** change `LLM__MODEL` and install its extra, e.g.
  `uv sync --extra anthropic` (also `google`, `bedrock`, `groq`).
- **A provider that needs more than a key** (as Azure needs an endpoint): add
  its settings to `LLMSettings` in `settings.py` and one `if` branch to
  `build_provider()` in `factory.py`.
- **A second model** (say a cheaper one for the router): build another
  `providers.Singleton(build_model, settings=...)` in `containers.py`.
- **A new kind of failure:** add a branch to `to_app_error()` in `errors.py`,
  or change what is retried in `is_transient()` in `retry.py`.

Checks live in `tests/unit/test_llm_factory.py`. The embedding model in
[RAG](../rag/README.md) reuses `build_provider()`; [agents](../agents/README.md)
use the model built here.

## Files in this folder

| File | What it does |
|---|---|
| `factory.py` | Builds the model from `LLM__` settings (`build_model`) and the provider client (`build_provider`). Start here. |
| `reliable_model.py` | `ReliableModel`: adds the timeout, retries and clear errors to every call. |
| `retry.py` | Decides which failures are retried and how long to wait (`retry_policy`, `is_transient`). |
| `errors.py` | Turns provider failures into app errors (`to_app_error`). |
| `__init__.py` | Marks the folder as a package and lists the files above. |
