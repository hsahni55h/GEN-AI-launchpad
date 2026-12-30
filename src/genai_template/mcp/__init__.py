"""MCP (Model Context Protocol) integration layer.

This package provides two complementary capabilities.

───────────────────────────────────────────────────────────────────────────────
DIRECTION 1 — YOUR APP AS AN MCP CLIENT (CONSUMING EXTERNAL TOOLS)
───────────────────────────────────────────────────────────────────────────────
Connect your Pydantic AI agents to any MCP server in the ecosystem
(GitHub, Slack, filesystem, databases, web search, etc.) without writing
custom tool code.  List server connections in MCP__CLIENT_SERVERS and
they become available to your agents automatically.

    See: mcp/client.py, mcp/settings.py

───────────────────────────────────────────────────────────────────────────────
DIRECTION 2 — YOUR APP AS AN MCP SERVER (EXPOSING CAPABILITIES)
───────────────────────────────────────────────────────────────────────────────
Expose your chat and knowledge-base capabilities so external MCP clients
(Claude Desktop, other AI apps) can call them as tools.

    See: mcp/server.py

    Run the server:
        python -m genai_template.mcp.server

    Register with Claude Desktop (claude_desktop_config.json):
        {
          "mcpServers": {
            "genai-template": {
              "command": "python",
              "args": ["-m", "genai_template.mcp.server"]
            }
          }
        }

Quick-start — add an MCP server your agents can use:
1. Set MCP__ENABLED=true and add the server to MCP__CLIENT_SERVERS in your
   .env file (see mcp/settings.py for examples)
2. Put any secret it needs (e.g. a GitHub token) in that entry's "env" field
3. That's it — the QA agent (and any agent that opts in) gets the tools.
"""
