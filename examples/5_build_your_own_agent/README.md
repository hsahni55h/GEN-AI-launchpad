# Demo 5: build your own agent

## What it shows

How to add a new agent to the app, step by step, using a **math helper** as
the example. An agent is an AI with instructions and tools (small Python
functions it can call). The math helper has one tool, `calculate`, because
LLMs often get sums wrong; the tool does the arithmetic in Python.

This folder has the finished result, ready to run, and kept out of the app
so the app stays small:

- [math_agent.py](math_agent.py): the agent and its tool.
- [math_agent.yaml](math_agent.yaml): the agent's instructions (its prompt).
- [run.py](run.py): runs the agent on its own, then in a team with a router.

## Run it

No server needed:

```bash
uv run python examples/5_build_your_own_agent/run.py
```

With the fake AI you'll see:

```text
== 1. Ask the math helper directly ==
You:  We spent 86.40 on dinner. What is each share if 3 people split it with a 10% tip?
Tool: calculate -> Could not calculate 'a': only numbers and + - * / % ** ( ) are allowed
Math: a

== 2. Put it in a team: a router picks the agent ==
You:    What is 15% of 80?
Router: send to 'math' because: Fake LLM: always picks the first agent, 'math'.
math: a
```

The fake AI calls every tool once with placeholder text (`a`), so you can see
the tool being called and its reply. With a real AI (this is a real run with
`openai:gpt-4.1-mini`; the exact steps can differ each run), the agent works
it out with the tool and the router picks `math` because of its description,
not because it is first:

```text
Tool: calculate -> 86.40 * 0.10 = 8.64
Tool: calculate -> 86.40 + (86.40 * 0.10) = 95.04
Tool: calculate -> (86.40 + (86.40 * 0.10)) / 3 = 31.68
Math: Each share is $31.68. ((86.40 + 86.40 * 0.10) / 3 = 31.68)
...
Router: send to 'math' because: The user is asking for a percentage calculation, ...
math: 15% of 80 is 12 (0.15 * 80 = 12)
```

```bash
LLM__MODEL=openai:gpt-4o-mini LLM__API_KEY=sk-... uv run python examples/5_build_your_own_agent/run.py
LLM__MODEL=openai:llama3.2 LLM__BASE_URL=http://localhost:11434/v1 uv run python examples/5_build_your_own_agent/run.py
```

## Add it to the app, step by step

Four places to touch. The same steps work for any agent: rename `math` to
your agent's name.

### 1. The prompt

Copy [math_agent.yaml](math_agent.yaml) to `prompts/system/math_agent.yaml`.
Its `name`, `system/math_agent`, is how the agent asks for it:

```yaml
name: system/math_agent
version: v1
template: |
  You are a friendly math helper. You solve everyday sums: totals,
  percentages, splitting a bill, unit prices.

  ## Guidelines

  - Always use the calculate tool for the arithmetic. Never do it in your head.
  - Write a percentage as a multiplication, e.g. 15% of 80 is 0.15 * 80.
  - Give the final answer first, then one short line showing the working.
  - If the question is not about numbers, say that you only help with math.
```

Prompts live in files, not in code, so you can change the wording without
touching Python. See [prompts/](../../src/genai_template/prompts/README.md).

### 2. The agent

Copy [math_agent.py](math_agent.py) to
`src/genai_template/agents/math_agent.py`. It has three parts:

```python
class MathAnswer(BaseModel):
    """The math helper's reply: the answer and how it was worked out."""

    answer: str = Field(description="The final answer, in one short sentence")
    working: str = Field(default="", description="The calculation that gives the answer")

    def to_text(self) -> str:
        """Return the reply text the user sees (see agents/base.py TextOutput)."""
        return f"{self.answer} ({self.working})" if self.working else self.answer


def calculate(expression: str) -> str:
    """Work out an arithmetic expression and return the result.

    Args:
        expression: A sum using numbers, + - * / % ** and brackets,
            e.g. "0.15 * 80" or "(12.50 + 8) / 3".

    Returns:
        The result, or a short message saying why it could not be worked out.
    """
    try:
        result = _evaluate(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"Could not calculate {expression!r}: {exc}"
    return f"{expression} = {round(result, 6):g}"


def create_math_agent(model: Model[Any]) -> Agent[AgentDeps, MathAnswer]:
    """Build the math helper agent for the given LLM model."""
    agent: Agent[AgentDeps, MathAnswer] = Agent(model, output_type=MathAnswer, retries={"tools": 2})

    @agent.instructions
    async def load_system_prompt(ctx: RunContext[AgentDeps]) -> str:
        """Load the instructions from the prompt store (prompts/system/math_agent.yaml)."""
        return await ctx.deps.prompt_store.render("system/math_agent")

    agent.tool_plain(calculate)

    return agent
```

- **The output model** (`MathAnswer`) is the shape of the reply. Every
  agent's output needs a `to_text()` method: the app uses it for the reply
  the user sees and the one saved in the history.
- **The tool** (`calculate`) is a plain function. The AI reads its docstring
  to decide when and how to call it, so write the docstring for the AI.
  `_evaluate` (in the file) only allows numbers and `+ - * / % **`, so the AI
  cannot run any other code. A tool that needs the app's services (such as
  the document store) takes `ctx` first and is added with `agent.tool`; see
  [agents/tools/retrieval.py](../../src/genai_template/agents/tools/retrieval.py).
- **The factory** (`create_math_agent`) builds the agent for a given model,
  so the app can pass its configured AI and tests can pass the fake one.

### 3. Wire it in

Open [src/genai_template/containers.py](../../src/genai_template/containers.py)
and search for "STEP":

```python
# Next to the other agent imports (ruff check --fix sorts them):
from genai_template.agents.math_agent import create_math_agent

# STEP 1: what the agent does. The router reads this to pick an agent.
_AGENT_REGISTRY_DESCRIPTIONS: dict[str, str] = {
    "qa": "Answer questions and retrieve information from the knowledge base",
    "math": "Do arithmetic: totals, percentages, splitting bills",
}

# STEP 2: how to build it. It shares the app's one AI model (the LLM__ settings).
math_agent = providers.Singleton(create_math_agent, model=llm_model)

# STEP 3: register it, with the same name as in STEP 1.
_agent_registry = providers.Dict(
    qa=qa_agent,
    math=math_agent,
)
```

Nothing else changes: the router, the orchestrator and the API all read the
registry.

### 4. Call it

Restart the app (`make demo`). The new agent is reached through the team
endpoints; `/chat` and `/chat/stream` always use the `qa` agent.

```bash
# Ask several agents at once
curl -s -X POST http://127.0.0.1:8000/api/v1/chat/fan-out \
  -H "Content-Type: application/json" \
  -d '{"message": "What is 15% of 80?", "agent_names": ["qa", "math"]}'

# Let the router pick (with a real AI it picks "math")
curl -s -X POST http://127.0.0.1:8000/api/v1/chat/orchestrate \
  -H "Content-Type: application/json" \
  -d '{"message": "What is 15% of 80?"}'
```

With the fake AI the fan-out reply has both answers:
`{"results": {"qa": {"answer": "a", ...}, "math": {"answer": "a", "working": ""}}, ...}`.
The fake router always picks the first registered agent (`qa`); a real AI
reads the descriptions and picks `math`.

To check it with tests, copy how
[tests/unit/test_orchestrator.py](../../tests/unit/test_orchestrator.py)
builds agents with the fake model, then run `make test`.

## Files that make it work

- [agents/](../../src/genai_template/agents/README.md): the QA agent this one
  is modelled on, the router and the orchestrator.
- [containers.py](../../src/genai_template/containers.py): where agents are
  built and registered.
- [prompts/](../../src/genai_template/prompts/README.md): how prompts are
  stored and loaded.
- [llm/](../../src/genai_template/llm/README.md): how `LLM__MODEL` becomes the
  AI the agents use.
