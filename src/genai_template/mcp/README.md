# MCP

Share tools between this app and other AI apps, in both directions.

## What it is

**MCP** (Model Context Protocol) is a standard way for AI apps to share tools.
An MCP **server** offers tools; an MCP **client** (an AI app) connects to it and
lets its LLM call those tools.

This folder does both:

- **Client** (`client.py`): your agents use tools from other MCP servers
  (GitHub, file system, Slack, ...). The LLM sees those tools next to the
  agent's own tools and calls them the same way.
- **Server** (`server.py`): this app becomes an MCP server, so apps such as
  Claude Desktop can use two of its tools, `chat` (ask the QA agent) and
  `search_knowledge_base` (search the stored documents), plus one read-only
  resource, `conversation://{id}` (a saved conversation).

Both need the optional `mcp` extra: `uv sync --extra mcp`.

## When to use it

- **Client:** an agent should use tools someone else already built, without
  you writing the tool code. MCP is off by default; with it off nothing is
  imported or started.
- **Server:** another AI app should answer from your knowledge base. The server
  runs as its own process, so with the default `in_memory`
  [vector store](../vectorstore/README.md) it does not see documents uploaded
  through the REST API. Use a shared store for that.

## How to use it

**Client.** Turn MCP on and list the servers as JSON in `.env`:

```bash
MCP__ENABLED=true
MCP__CLIENT_SERVERS='[{"name": "filesystem", "transport": "stdio", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/data"]}]'
```

`"stdio"` starts the server as a child process on this machine. For a server
already running elsewhere use `{"name": "...", "transport": "http", "url": "http://host:8001/mcp"}`.
Put any secret the server needs in the entry's `"env"` field, and keep that line
out of git. `containers.py` already calls `build_mcp_servers()` once and passes
the result to the QA agent as `mcp_servers`; nothing else is needed.

**Server.** Run it from the project root:

```bash
python -m genai_template.mcp.server                                # stdio, for Claude Desktop
python -m genai_template.mcp.server --transport http --port 8001   # local testing only
```

For Claude Desktop, add this under `"mcpServers"` in `claude_desktop_config.json`.
`uv --directory` runs the server with this project's packages from any folder
(if Claude Desktop can't find `uv`, use its full path, from `which uv`):

```json
"genai-template": {
  "command": "uv",
  "args": ["--directory", "/absolute/path/to/GEN-AI-launchpad",
           "run", "python", "-m", "genai_template.mcp.server"],
  "env": {
    "MCP__SERVER_USER_ID": "alice",
    "DATABASE_URL": "postgresql+asyncpg://genai:genai@localhost:5432/genai_template",
    "REDIS_URL": "redis://localhost:6379/0"
  }
}
```

The server reads the project's `.env` too, so the `LLM__*` settings (and the
database and Redis, if they are there already) can stay in `.env`; values in
`"env"` win. The `chat` tool saves conversations, so it needs the same
database and Redis as the API. With the default `in_memory` store, its
knowledge base is its own, separate from the API's.

Server settings: `MCP__SERVER_TRANSPORT` (`stdio` or `http`), `MCP__SERVER_HOST`,
`MCP__SERVER_PORT` (default 8001), `MCP__SERVER_NAME` and `MCP__SERVER_USER_ID`
(the one user the server acts as; it only reads that user's conversations).
HTTP has no login yet, so it only starts when `ENV` is `dev` or `test`. The
`conversation://` resource needs the database (`make migrate`); the tools don't.

## How to swap or extend it

- **Give another agent the MCP tools:** add an `mcp_servers` argument to its
  factory, pass `toolsets=mcp_servers or []` to `Agent`, and wire it in
  `containers.py` the way the QA agent is (see [agents](../agents/README.md)).
- **Add a server tool:** add a function with `@mcp.tool()` in
  `_register_tools()` in `server.py`. Its docstring is what the client's LLM
  reads to decide when to call it, so write it for the LLM.
- **Add a server resource:** add a function with `@mcp.resource("name://{id}")`
  in `_register_resources()`.
- **Support another client transport:** add a branch to `_build_one_server()`
  in `client.py`, and the new name to `MCPServerConfig.transport`.

## Files in this folder

| File | What it does |
|---|---|
| `client.py` | `build_mcp_servers()`: turns `MCP__CLIENT_SERVERS` into pydantic-ai MCP objects for agents. |
| `server.py` | Runs this app as an MCP server with the `chat` and `search_knowledge_base` tools. |
| `settings.py` | The `MCP__*` settings (`MCPSettings`, `MCPServerConfig`). |
| `__init__.py` | Marks the folder as a package and lists the files above. |
