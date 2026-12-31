"""Tests for `make demo`: the API must work with no keys and no services.

The test reads the demo settings straight from the Makefile, so if someone
changes the demo target, this test checks the new values too.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient

from genai_template.main import create_app
from genai_template.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _demo_env_from_makefile() -> dict[str, str]:
    """The KEY=value pairs of DEMO_ENV in the Makefile."""
    makefile = (PROJECT_ROOT / "Makefile").read_text()
    block = re.search(r"^DEMO_ENV = (.*?)\n\n", makefile, re.S | re.M)
    assert block, "DEMO_ENV not found in the Makefile"
    return dict(re.findall(r"([A-Z_]+)=(\S+)", block.group(1)))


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
    assert demo["LLM__PROVIDER"] == "test"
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
