"""Tests for `make demo`: the API must work with no keys and no services.

The test reads the demo settings straight from the Makefile, so if someone
changes the demo target, this test checks the new values too.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from genai_template.agents.base import AgentDeps
from genai_template.main import create_app
from genai_template.prompts.composite import CompositePromptStore
from genai_template.prompts.yaml_store import YamlPromptStore
from genai_template.settings import Settings
from genai_template.vectorstore.in_memory import InMemoryVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = PROJECT_ROOT / "examples"


def _demo_env_from_makefile() -> dict[str, str]:
    """The KEY=value pairs of DEMO_ENV in the Makefile.

    A value written as $${NAME:-default} (use NAME from the shell if set)
    counts as its default.
    """
    makefile = (PROJECT_ROOT / "Makefile").read_text()
    block = re.search(r"^DEMO_ENV = (.*?)\n\n", makefile, re.S | re.M)
    assert block, "DEMO_ENV not found in the Makefile"
    env = dict(re.findall(r"([A-Z_]+)=(\S+)", block.group(1)))
    return {key: re.sub(r"^\$\$\{\w+:-(.*)\}$", r"\1", value) for key, value in env.items()}


@pytest.fixture
async def demo_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AsyncClient]:
    """The app as `make demo` builds it, with the demo database in a temp folder."""
    for key, value in _demo_env_from_makefile().items():
        monkeypatch.setenv(key, value)
    database_url = f"sqlite+aiosqlite:///{tmp_path / 'demo.db'}"
    monkeypatch.setenv("DATABASE__URL", database_url)

    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_config.set_main_option("sqlalchemy.url", database_url)
    await asyncio.to_thread(command.upgrade, alembic_config, "head")

    app = create_app(Settings())
    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    async with AsyncClient(transport=transport, base_url="http://demo") as client:
        yield client
    # The test client doesn't run the app's shutdown step, so close the database here.
    await app.state.container.db_engine().dispose()


def test_demo_settings_need_no_keys_or_services() -> None:
    demo = _demo_env_from_makefile()
    assert demo["LLM__MODEL"] == "test"
    assert demo["VECTOR_STORE__PROVIDER"] == "in_memory"
    assert demo["DATABASE__URL"].startswith("sqlite")
    assert demo["REDIS__URL"] == "memory://"


async def test_demo_health_chat_and_ingest(demo_client: AsyncClient) -> None:
    health = await demo_client.get("/api/v1/health")
    assert health.status_code == 200

    chat = await demo_client.post("/api/v1/chat", json={"message": "What is the refund policy?"})
    assert chat.status_code == 200, chat.text
    assert chat.json()["conversation_id"]
    assert chat.json()["answer"]["answer"]

    ingest = await demo_client.post(
        "/api/v1/ingest",
        json={"text": "Refunds are accepted within 30 days.", "source": "refunds.txt"},
    )
    assert ingest.status_code == 201, ingest.text
    assert ingest.json()["document_ids"]


# The demos in examples/ talk to the app over HTTP, so one real server is
# started for all of them, with the demo settings and a temp database.


@pytest.fixture(scope="module")
def demo_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Start the app like `make demo` on a free port and return its address."""
    database_url = f"sqlite+aiosqlite:///{tmp_path_factory.mktemp('demo') / 'demo.db'}"
    env = {**os.environ, **_demo_env_from_makefile(), "DATABASE__URL": database_url}
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], env=env, cwd=PROJECT_ROOT, check=True
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "--factory", "genai_template.main:create_app",
         "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        cwd=PROJECT_ROOT,
    )  # fmt: skip
    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(150):
            try:
                if httpx.get(f"{base_url}/api/v1/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        else:
            pytest.fail("The demo server did not start")
        yield base_url
    finally:
        server.terminate()
        server.wait(timeout=10)


def _run_example(script: str, env: dict[str, str]) -> str:
    """Run one example script and return what it printed; fail if it fails."""
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / script)],
        env={**os.environ, **env},
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("1_chatbot/run.py", "[user] What's my name?"),
        ("2_chat_with_docs/run.py", "Removed 4 chunks of brightleaf_holiday_policy.txt"),
        ("3_agent_team/run.py", "HTTP 422: Unknown agents requested: translator"),
    ],
)
def test_http_demos_run_against_the_demo_app(demo_server: str, script: str, expected: str) -> None:
    assert expected in _run_example(script, {"DEMO_BASE_URL": demo_server})


def test_build_your_own_agent_demo_runs_with_the_fake_llm() -> None:
    output = _run_example("5_build_your_own_agent/run.py", {"LLM__MODEL": "test"})
    assert "Router: send to 'math'" in output


def _load_math_agent_module() -> Any:
    """Import examples/5_build_your_own_agent/math_agent.py (it is not a package)."""
    path = EXAMPLES / "5_build_your_own_agent" / "math_agent.py"
    spec = importlib.util.spec_from_file_location("math_agent", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_math_agent_calculate_tool_only_allows_arithmetic() -> None:
    calculate = _load_math_agent_module().calculate
    assert calculate("86.40 * 1.10 / 3") == "86.40 * 1.10 / 3 = 31.68"
    assert calculate("(2 + 3) ** 2 % 7") == "(2 + 3) ** 2 % 7 = 4"
    assert "only numbers" in calculate("__import__('os')")
    assert "not allowed" in calculate("9 ** 9 ** 9")
    assert "division by zero" in calculate("1 / 0")


async def test_math_agent_uses_its_tool_when_the_llm_asks() -> None:
    module = _load_math_agent_module()

    # Stands in for a real LLM: call calculate, then answer with its result.
    def fake_llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("calculate", {"expression": "0.15 * 80"})])
        tool_result = messages[-1].parts[0].content  # type: ignore[union-attr]
        output = {"answer": "15% of 80 is 12.", "working": tool_result}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    deps = AgentDeps(
        conversation_id=uuid.uuid4(),
        user_id="demo-user",
        vector_store=InMemoryVectorStore(),
        prompt_store=CompositePromptStore(YamlPromptStore(EXAMPLES / "5_build_your_own_agent")),
    )
    result = await module.create_math_agent(FunctionModel(fake_llm)).run("15% of 80?", deps=deps)
    assert result.output.to_text() == "15% of 80 is 12. (0.15 * 80 = 12)"


async def test_mcp_demo_server_searches_the_sample_documents() -> None:
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable, args=[str(EXAMPLES / "4_mcp" / "server.py")], cwd=PROJECT_ROOT
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        result = await session.call_tool("search_knowledge_base", {"query": "paid holiday days"})
    text = result.content[0].text  # type: ignore[union-attr]
    assert "27 days of paid holiday" in text
    assert "Source: brightleaf_holiday_policy.txt" in text
