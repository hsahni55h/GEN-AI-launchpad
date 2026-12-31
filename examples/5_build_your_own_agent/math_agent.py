"""An example agent: a math helper with one tool, calculate.

It answers everyday number questions ("What is 15% of 80?") and returns a
MathAnswer: the answer, plus the working that led to it. Its instructions
come from the prompt store (system/math_agent). Its tool, calculate, does the
arithmetic in Python, because LLMs often get sums wrong.

Copy this file to src/genai_template/agents/math_agent.py to add the agent to
the app; examples/5_build_your_own_agent/README.md lists the other steps.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model

from genai_template.agents.base import AgentDeps

_OPERATORS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class MathAnswer(BaseModel):
    """The math helper's reply: the answer and how it was worked out."""

    answer: str = Field(description="The final answer, in one short sentence")
    working: str = Field(default="", description="The calculation that gives the answer")

    def to_text(self) -> str:
        """Return the reply text the user sees (see agents/base.py TextOutput)."""
        return f"{self.answer} ({self.working})" if self.working else self.answer


def _evaluate(node: ast.AST) -> float:
    """Work out a parsed sum, allowing only numbers and + - * / % ** ( )."""
    value = node.value if isinstance(node, ast.Constant) else None
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("powers above 100 are not allowed")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / % ** ( ) are allowed")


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
    """Build the math helper agent for the given LLM model.

    Args:
        model: The LLM to use (from build_model(), or TestModel in tests).

    Example:
        agent = create_math_agent(build_model(settings.llm))
        result = await agent.run("What is 15% of 80?", deps=deps)
        print(result.output.to_text())
    """
    agent: Agent[AgentDeps, MathAnswer] = Agent(model, output_type=MathAnswer, retries={"tools": 2})

    @agent.instructions
    async def load_system_prompt(ctx: RunContext[AgentDeps]) -> str:
        """Load the instructions from the prompt store (prompts/system/math_agent.yaml)."""
        return await ctx.deps.prompt_store.render("system/math_agent")

    # tool_plain: the tool needs nothing from the app. A tool that uses the
    # app's services takes ctx first instead; see agents/tools/retrieval.py.
    agent.tool_plain(calculate)

    return agent
