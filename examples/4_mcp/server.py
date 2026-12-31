"""Demo 4: the project's MCP server, with sample documents already loaded.

The real server (python -m genai_template.mcp.server) starts with an empty
in-memory knowledge base, because it runs as its own process and cannot see
documents added through the REST API. This small launcher fills that
knowledge base with every .txt and .md file in examples/4_mcp/documents/,
then runs the same server over stdio, the way Claude Desktop talks to it.

Run it from the project root (needs `uv sync --extra mcp`):

    uv run python examples/4_mcp/server.py

It uses the same no-keys setup as `make demo`. Any of these settings you set
yourself (for example LLM__MODEL for the chat tool) win.
"""

import asyncio
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DEMO_SETTINGS = {
    "ENV": "dev",
    "LLM__MODEL": "test",
    "VECTOR_STORE__PROVIDER": "in_memory",
    "EMBEDDING__MODEL": "fake",
    "DATABASE__URL": f"sqlite+aiosqlite:///{ROOT / 'demo.db'}",
    "REDIS__URL": "memory://",
    "PHOENIX__ENABLED": "false",
    "MCP__SERVER_USER_ID": "dev-user",
}
for name, value in DEMO_SETTINGS.items():
    os.environ.setdefault(name, value)

# Imported after the settings above, so the app reads them.
from genai_template.containers import ApplicationContainer  # noqa: E402
from genai_template.mcp.server import _create_mcp_server  # noqa: E402
from genai_template.observability.logging import setup_logging  # noqa: E402


async def load_documents(
    container: ApplicationContainer, folder: Path = HERE / "documents"
) -> list[str]:
    """Add every .txt and .md file in the folder to the knowledge base.

    Returns:
        The names of the files that were added.
    """
    service = container.ingestion_service()
    added = []
    for path in sorted(folder.glob("*")):
        if path.suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
            await service.ingest_text(text, path.name, chunk_strategy="paragraph", chunk_size=120)
            added.append(path.name)
    return added


def main() -> None:
    """Load the sample documents, then serve MCP over stdio until the client quits."""
    container = ApplicationContainer()
    # Logs go to stderr: over stdio, stdout carries the MCP messages.
    setup_logging(container.settings(), stream=sys.stderr)
    added = asyncio.run(load_documents(container))
    print(f"Loaded {len(added)} document(s): {', '.join(added)}", file=sys.stderr)
    _create_mcp_server(container=container).run()


if __name__ == "__main__":
    main()
