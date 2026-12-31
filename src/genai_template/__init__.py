"""GenAI Template: ready-to-use building blocks for a GenAI web app.

Each folder is one building block you can use, change or replace:

- agents/: the AI agents (an LLM plus instructions and tools) and the router that picks one.
- rag/: prepares documents for RAG (look things up first, then answer): chunking, embeddings.
- vectorstore/: where document chunks are saved and searched.
- llm/: builds the LLM from the LLM__MODEL setting, for any supported provider.
- memory/: chat history, kept in the database with a Redis cache for recent messages.
- mcp/: MCP (a standard way to share tools with AI apps), as client and as server.
- prompts/: loads prompt text from YAML files and, optionally, the database.
- api/: the FastAPI web routes, login check, middleware and error responses.
- observability/: logging and tracing (a record of each request and LLM call).
- persistence/: the database connection, tables and migrations.
- services/: the use cases (chat, orchestrate, ingest) that tie the blocks together.

Top-level files: main.py (starts the app), settings.py (all settings),
containers.py (builds and connects everything), exceptions.py (app errors).
"""
