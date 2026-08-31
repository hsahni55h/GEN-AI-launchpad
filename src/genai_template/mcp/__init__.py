"""MCP (Model Context Protocol) integration layer.

This package provides two complementary capabilities.

───────────────────────────────────────────────────────────────────────────────
DIRECTION 1 — YOUR APP AS AN MCP CLIENT (CONSUMING EXTERNAL TOOLS)
───────────────────────────────────────────────────────────────────────────────
Connect your Pydantic AI agents to any MCP server in the ecosystem
(GitHub, Slack, filesystem, databases, web search, etc.) without writing
custom tool code.  Configure server connections in base.yaml/dev.yaml and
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
1. Add config to mcp.client_servers in base.yaml (or dev.yaml for local)
2. Set any required secrets as environment variables (e.g. GITHUB_TOKEN)
3. That's it — the QA agent (and any agent that opts in) gets the tools.
"""
