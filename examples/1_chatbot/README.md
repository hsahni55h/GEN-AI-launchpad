# Demo 1: a chatbot that remembers

## What it shows

A plain chatbot built from the project's ready parts:

- **Memory**: you say "Hi, my name is Sara", then ask "What's my name?" in
  the same conversation. The app loads the earlier messages and sends them to
  the AI, so it can answer "Sara".
- **Streaming**: the next answer arrives piece by piece, like in ChatGPT,
  using Server-Sent Events (SSE, a standard way for a server to push text
  bit by bit).
- **Saved conversations**: every message is stored in the database, so you
  can list your conversations and read them back.

## Run it

In one terminal, start the app (no keys or services needed):

```bash
make demo
```

In a second terminal, run the demo:

```bash
uv run python examples/1_chatbot/run.py
```

## What you'll see

With the fake AI that `make demo` uses, every answer is just the placeholder
`a`. The fake AI never reads your words; it is there so everything else runs
without a key. The memory, streaming and saving still really happen:

```text
== 1. Two messages in the same conversation ==
You: Hi, my name is Sara
Bot: a
You: What's my name?
Bot: a

== 2. The same conversation, streamed piece by piece ==
You: Tell me a fun fact about the sea, in two sentences.
Bot: a

== 3. Saved messages in this conversation ==
[user] Hi, my name is Sara
[assistant] a
[user] What's my name?
[assistant] a
[user] Tell me a fun fact about the sea, in two sentences.
[assistant] a

== 4. Your latest conversations ==
589b545a-4e7e-4e13-9bd7-bc6319f9153b  Hi, my name is Sara
```

With a real AI, the second answer is something like "Your name is Sara.",
and the fun fact appears word by word instead of all at once.

## Use a real AI

Stop `make demo` (Ctrl+C) and start it again with a model. Everything else
stays the same.

```bash
# OpenAI
LLM__MODEL=openai:gpt-4o-mini LLM__API_KEY=sk-... make demo

# Claude (first run: uv sync --extra anthropic)
LLM__MODEL=anthropic:claude-sonnet-4-5 LLM__API_KEY=sk-ant-... make demo

# Free and local: Ollama (https://ollama.com), after `ollama pull llama3.2`
LLM__MODEL=openai:llama3.2 LLM__BASE_URL=http://localhost:11434/v1 make demo
```

Ollama speaks the same API as OpenAI, so it uses the `openai:` prefix with
Ollama's address, and needs no key. See
[Plug in your own](../../README.md#plug-in-your-own) for other providers.

## Files that make it work

- [api/v1/chat.py](../../src/genai_template/api/v1/chat.py): the `/chat` and
  `/chat/stream` endpoints.
- [api/v1/sessions.py](../../src/genai_template/api/v1/sessions.py): list
  conversations and read their messages.
- [services/chat_service.py](../../src/genai_template/services/chat_service.py):
  one chat turn: load history, ask the agent, save both messages.
- [memory/](../../src/genai_template/memory/README.md): keeps the history,
  with a cache in front of the database.
- [agents/qa_agent.py](../../src/genai_template/agents/qa_agent.py): the agent
  that writes the answer.
