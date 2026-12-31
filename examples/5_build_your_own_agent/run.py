"""Demo 5: run the example math helper agent, alone and in a team.

No server needed. From the project root:

    uv run python examples/5_build_your_own_agent/run.py

It uses the fake AI unless LLM__MODEL is set (for example
LLM__MODEL=openai:gpt-4o-mini LLM__API_KEY=sk-...).
"""

import asyncio
import logging
import os
import uuid
from pathlib import Path

import structlog
from math_agent import create_math_agent
from pydantic_ai.messages import ToolCallPart, ToolReturnPart

from genai_template.agents.base import AgentDeps
from genai_template.agents.orchestrator import AgentOrchestrator, create_router_agent
from genai_template.agents.qa_agent import create_qa_agent
from genai_template.llm.factory import build_model
from genai_template.prompts.composite import CompositePromptStore
from genai_template.prompts.yaml_store import YamlPromptStore
from genai_template.settings import LLMSettings
from genai_template.vectorstore.in_memory import InMemoryVectorStore

HERE = Path(__file__).resolve().parent
# Only show warnings and errors from the app, so the conversation stands out.
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))


async def main() -> None:
    """Ask the math helper directly, then let a router pick it from a team."""
    llm = LLMSettings(
        model=os.environ.get("LLM__MODEL", "test"),
        api_key=os.environ.get("LLM__API_KEY", ""),
        base_url=os.environ.get("LLM__BASE_URL", ""),
    )
    model = build_model(llm)
    # Prompts from this folder (math_agent.yaml). In the app, the file goes
    # in prompts/system/ and the app's own prompt store finds it.
    prompts = CompositePromptStore(YamlPromptStore(HERE))
    deps = AgentDeps(
        conversation_id=uuid.uuid4(),
        user_id="demo-user",
        vector_store=InMemoryVectorStore(),
        prompt_store=prompts,
    )
    math_agent = create_math_agent(model)

    print("== 1. Ask the math helper directly ==")
    question = "We spent 86.40 on dinner. What is each share if 3 people split it with a 10% tip?"
    result = await math_agent.run(question, deps=deps)
    print(f"You:  {question}")
    for message in result.all_messages():
        for part in message.parts:
            if isinstance(part, ToolCallPart) and part.tool_name == "calculate":
                print(f"Tool: calculate({part.args_as_dict().get('expression')!r})")
            elif isinstance(part, ToolReturnPart) and part.tool_name == "calculate":
                print(f"   -> {part.content}")
    print(f"Math: {result.output.to_text()}\n")

    print("== 2. Put it in a team: a router picks the agent ==")
    descriptions = {
        "math": "Do arithmetic: totals, percentages, splitting bills",
        "qa": "Answer questions and retrieve information from the knowledge base",
    }
    team = {"math": math_agent, "qa": create_qa_agent(model)}
    orchestrator = AgentOrchestrator(create_router_agent(model, descriptions), team)
    question = "What is 15% of 80?"
    routed = await orchestrator.route(question, deps)
    print(f"You:    {question}")
    print(f"Router: send to '{routed.agent_name}' because: {routed.routing.reasoning}")
    print(f"{routed.agent_name}: {routed.output.to_text()}")


if __name__ == "__main__":
    asyncio.run(main())
