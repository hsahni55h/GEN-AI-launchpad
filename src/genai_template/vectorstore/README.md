# Vector store

Where your documents are saved, and how the app finds the pieces that answer a
question.

## What it is

A **vector store** is a database for text chunks (small pieces of your
documents). Given a question, it returns the chunks most related to it. The
RAG tools (retrieval-augmented generation: look things up first, then let the
LLM answer) use it to give the LLM the right context.

Usually a vector store compares **embeddings** (lists of numbers that capture
the meaning of a text), so "car" also finds "automobile". The store that ships
here is simpler: it matches on shared words.

All stores follow the same contract, `VectorStore` in `base.py`. The rest of
the app only talks to that contract, so you can swap the store without
touching agents, tools or the API.

## When to use it

- **Ingesting documents:** `POST /api/v1/ingest` splits a document into chunks
  and saves them here (`upsert`).
- **Answering questions:** the retrieval tool and the MCP server search here
  before the LLM answers (`search`).
- **Managing documents:** list or delete what's stored (`list_sources`,
  `delete_by_source`).

The default `in_memory` store is for local development, tests and demos. Data
is lost when the app stops, so for production plug in a real database (see
below).

## How to use it

Pick the store with one setting (in `.env`):

```bash
VECTOR_STORE__PROVIDER=in_memory    # the default, works with no setup
VECTOR_STORE__SEARCH_TOP_K=20       # the most results one search may return
```

In code, get the store from the container and wrap calls in
`vector_store_errors()`, so a store failure becomes a clean HTTP 502:

```python
from genai_template.vectorstore.base import vector_store_errors

store = container.vector_store()

with vector_store_errors():
    await store.upsert([{"content": "Refunds within 30 days.", "source": "policy.pdf"}])
    results = await store.search("refund policy", top_k=3)

for r in results:
    print(r.score, r.metadata["source"], r.content)
```

## How to swap or extend it

To use your own database (any cloud or local vector database):

1. Create `vectorstore/<your_store>.py` with a class that has the async methods
   of `VectorStore` in `base.py`: `search`, `upsert`, `delete`,
   `delete_by_source`, `list_sources`, `ping`. No base class is needed.
2. In `upsert`, save the vector that ingestion puts in `document["embedding"]`.
   In `search`, embed the query with the `EmbeddingService` first.
3. Add your store's name to `VectorStoreSettings.provider` in `settings.py`.
4. Add a branch for it in `_build_vector_store()` in `containers.py`.
5. Set `VECTOR_STORE__PROVIDER=<your_store>` and run the checks in
   `tests/unit/test_vector_store.py` against it.

`azure_search.py` is a worked skeleton of these steps for Azure AI Search.

## Files in this folder

| File | What it does |
|---|---|
| `base.py` | The `VectorStore` contract, the `SearchResult` type, and helpers (`vector_store_errors`, `clamp_top_k`). |
| `in_memory.py` | The default store: keeps chunks in memory and ranks them by shared words. |
| `azure_search.py` | Unfinished Azure AI Search store, with step-by-step notes for finishing it. |
| `__init__.py` | Marks the folder as a package and lists the files above. |
