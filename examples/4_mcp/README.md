# Demo 4: use the knowledge base from Claude Desktop (MCP)

## What it shows

MCP (Model Context Protocol) is a standard way for AI apps to share tools.
This project can run as an MCP **server**: another AI app, such as Claude
Desktop, connects to it and its AI can call two tools:

- `search_knowledge_base`: find the best matching parts of your documents.
- `chat`: ask this project's own QA agent a question.

In this demo you ask Claude Desktop about a made-up company's holiday policy.
Claude cannot know it, so it calls `search_knowledge_base` on your server and
answers from the result.

There is no script to run: you connect an app to the server.

## One thing to know first

The MCP server runs as its own process, started by Claude Desktop. With the
default in-memory store (documents kept in that process's memory), it has its
**own** knowledge base, separate from the API's. Documents you add with
`POST /ingest` (as in [demo 2](../2_chat_with_docs/README.md)) are not seen by
it.

So this folder has a small launcher, [server.py](server.py). It loads every
`.txt` and `.md` file in [documents/](documents/) into the server's knowledge
base, then starts the normal MCP server. To share one knowledge base between
the API and the MCP server, use a shared store instead, such as Azure AI
Search; see [vectorstore/](../../src/genai_template/vectorstore/README.md).

## Step by step

1. **Install the MCP extra and create the demo database** (once):

   ```bash
   uv sync --extra mcp
   make demo        # creates demo.db; stop it with Ctrl+C when it has started
   ```

   The database is only needed by the `chat` tool, which saves conversations.

2. **Add the server to Claude Desktop.** Open Claude Desktop, go to
   Settings > Developer > Edit Config. This opens `claude_desktop_config.json`
   (on macOS in `~/Library/Application Support/Claude/`, on Windows in
   `%APPDATA%\Claude\`). Add this, with the full path to your copy of the
   project:

   ```json
   {
     "mcpServers": {
       "genai-launchpad-demo": {
         "command": "uv",
         "args": ["--directory", "/absolute/path/to/GEN-AI-launchpad",
                  "run", "--extra", "mcp", "python", "examples/4_mcp/server.py"]
       }
     }
   }
   ```

   If Claude Desktop can't find `uv`, use its full path (from `which uv`).

3. **Restart Claude Desktop.** The tools now show up in the tools menu of
   the message box.

4. **Ask:** "Using the genai-launchpad-demo knowledge base, how many holiday
   days do Brightleaf employees get?" Claude asks permission to call
   `search_knowledge_base`, gets back the matching text with its source
   (`brightleaf_holiday_policy.txt`) and answers: 27 days, plus public
   holidays.

5. **Use your own documents:** put `.txt` or `.md` files in
   [documents/](documents/) and restart Claude Desktop.

## What you'll see

Claude itself is a real AI, so the search answer is real even though the
server uses the no-keys settings of `make demo`. The tool result looks like:

```text
Found 3 result(s) for: 'How many days of paid holiday?'

[1] Score: 0.492
Brightleaf Studios holiday policy.

Every employee gets 27 days of paid holiday a year, plus public holidays.
    Source: brightleaf_holiday_policy.txt

[2] Score: 0.089
Holiday requests go to your team lead at least two weeks in advance, through the HR portal.
    Source: brightleaf_holiday_policy.txt

[3] Score: 0.075
Up to 5 unused days can be carried over to the next year. They must be used by 31 March.
    Source: brightleaf_holiday_policy.txt
```

The `chat` tool uses this project's agent, so with the fake AI it replies
with the placeholder `a`. To give it a real AI, add an `"env"` block next to
`"args"`, for example
`"env": {"LLM__MODEL": "openai:gpt-4o-mini", "LLM__API_KEY": "sk-..."}`
(or `"LLM__MODEL": "openai:llama3.2", "LLM__BASE_URL": "http://localhost:11434/v1"`
for a local Ollama). Values you set there win over the launcher's demo
settings.
With a real AI, `chat` answers from the same documents, for example
"Brightleaf employees receive 27 days of paid holiday per year, in addition
to public holidays." (`openai:gpt-4.1-mini`).

## Other MCP apps

Any MCP app that can start a server with a command works the same way: give
it the command `uv` and the arguments above. To try the tools without an AI
app, use the MCP Inspector, a small web page for calling MCP tools by hand
(needs Node.js):

```bash
npx @modelcontextprotocol/inspector uv run --extra mcp python examples/4_mcp/server.py
```

## Files that make it work

- [server.py](server.py): this demo's launcher (loads `documents/`, then
  starts the server).
- [mcp/server.py](../../src/genai_template/mcp/server.py): the real MCP
  server and its tools. Run it on its own with
  `python -m genai_template.mcp.server`.
- [mcp/](../../src/genai_template/mcp/README.md): MCP in both directions,
  including using other MCP servers' tools in your agents.
