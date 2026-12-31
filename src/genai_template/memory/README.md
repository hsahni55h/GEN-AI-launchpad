# Memory

What the app remembers of each conversation, so the LLM knows what was said
before.

## What it is

An LLM forgets everything between calls. To hold a conversation, the app
saves every turn (the user's question plus the reply) and sends the earlier
messages back with each new question.

`ConversationManager` in `manager.py` does this. It keeps everything in the
database (Postgres, the source of truth; see [persistence](../persistence/README.md))
and the newest messages in Redis (a fast in-memory store) for quick reads.
If Redis is down, it reads from the database, so chat keeps working.

How the cache fills: a new message is added to the cache only if that
conversation is already cached. So a new conversation's first turn goes only
to the database; the next `load()` reads it from there and fills the cache.
The cache keeps the newest `MEMORY__HISTORY_LIMIT` messages (default 50) and
forgets an idle conversation after `REDIS__SESSION_TTL_SECONDS`.

LLMs count text in **tokens** (pieces of words) and can only read so many at
once (the context window). So `load()` returns only the newest messages that
fit in a token budget. Long chats can also be folded into one short summary;
the old messages are marked archived, never deleted.

## When to use it

- **Before an agent runs:** load the history and pass it to `agent.run()`.
- **After the agent answers:** save the turn with `save_turn()`.
- **Before continuing a conversation id from the client:** call
  `ensure_owned()`, so users can't read each other's chats.

The [services](../services/README.md) already do all three for `/api/v1/chat`,
and `/api/v1/sessions` lists, reads and deletes saved conversations. You only
call this folder directly when you write a new service.

## How to use it

This is how `ChatService` uses it (`manager` is `container.conversation_manager()`):

```python
from genai_template.agents.base import output_text

await manager.ensure_owned(conversation_id, user_id)
history = await manager.load(conversation_id)
result = await agent.run(message, deps=deps, message_history=history)
await manager.save_turn(
    conversation_id,
    user_message=message,
    reply=output_text(result.output),
    new_messages=result.new_messages(),
)
```

For an agent with different tools (like the router), use
`load(conversation_id, text_only=True)`. Settings (in `.env`):

```bash
REDIS_URL=redis://localhost:6379/0   # or memory:// for an in-app stand-in (dev only)
REDIS__SESSION_TTL_SECONDS=1800      # how long an idle chat stays cached
MEMORY__HISTORY_LIMIT=50             # newest messages loaded and cached
```

## How to swap or extend it

- **Summaries:** write an async `Summarizer` (messages in, short text out) and
  call `summarize_if_needed()` after each turn. A ready example is commented
  out in `services/chat_service.py`.
- **Exact token counts:** change only `estimate_tokens()` in `token_utils.py`
  (for example to use a tokenizer for your model).
- **Another database:** write a class with the same methods as
  `ConversationRepo` and swap it in `containers.py` (`conversation_repo`).
- **Another cache:** do the same for `SessionCache` (`session_cache`).

## Files in this folder

| File | What it does |
|---|---|
| `manager.py` | `ConversationManager`: load, save and summarise history; the one class services use. |
| `conversation_repo.py` | `ConversationRepo`: saves and reads conversations and messages in the database. |
| `session_cache.py` | `SessionCache`: keeps recent messages per conversation in a Redis list. |
| `session.py` | `Session`: a cached conversation with token and message counts. |
| `model_messages.py` | Turns saved rows into pydantic-ai messages and back, including tool calls. |
| `token_utils.py` | Token estimates, `MessageDict`, and helpers to trim or split history. |
| `__init__.py` | Exports `ConversationManager`, `Session` and `Summarizer`. |
