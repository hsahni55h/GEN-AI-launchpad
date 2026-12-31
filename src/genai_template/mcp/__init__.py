"""MCP: share tools between this app and other AI apps.

MCP (Model Context Protocol) is a standard way for AI apps to share tools.
An MCP server offers tools; an MCP client (an AI app) connects and uses them.
This folder works in both directions:

- client.py: lets your agents use tools from other MCP servers (GitHub, files, ...).
- settings.py: the MCP__* settings, including the list of servers to connect to.
- server.py: runs this app as an MCP server, so apps like Claude Desktop can use
  its chat and document search (`python -m genai_template.mcp.server`).
"""
