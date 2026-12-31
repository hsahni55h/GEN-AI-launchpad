# RAG

The pieces that prepare your documents so the LLM can look things up in them.

## What it is

**RAG** (retrieval-augmented generation) means: first find the parts of your
documents that relate to a question, then give them to the LLM so it answers
from them instead of guessing.

This folder holds the two preparation steps:

- **Chunking** (`chunker.py`): cut a long text into **chunks** (small pieces
  that overlap a little), because models can only read a limited amount of
  text at once, and a search should return a few relevant pieces, not a whole
  document.
- **Embedding** (`embedder.py`): turn text into **embeddings** (lists of
  numbers that capture meaning), so a vector store can find chunks by meaning.

```
Adding a document:  text -> chunker -> embedder -> vector store
Answering:          question -> vector store search -> LLM answers with the found chunks
```

`services/ingestion_service.py` joins these steps into one call. Storing and
searching live in the [vector store](../vectorstore/README.md).

## When to use it

- **Adding documents:** `POST /api/v1/ingest` already chunks and embeds for you
  (via `IngestionService`). Call the functions here directly only in your own
  scripts or a new ingestion flow.
- **Searching by meaning:** a vector store that compares embeddings needs a
  real embedding model. The default `in_memory` store matches words, so the
  default `fake` embedder (all zeros, no API calls) is enough there.

## How to use it

```python
from genai_template.rag.chunker import chunk_document

chunks = chunk_document(text, strategy="paragraph", chunk_size=800, chunk_overlap=64)
docs = [c.to_document("policy.pdf", {"doc_type": "policy"}) for c in chunks]

embedder = container.embedder()  # built by build_embedder(settings.embedding)
vectors = await embedder.embed_batch([c.text for c in chunks])
```

Chunking options: `strategy="fixed"` (default, cut every `chunk_size`
characters) or `"paragraph"` (cut at blank lines). A good start is
`chunk_size=512`, `chunk_overlap=64`. The same three fields can be sent in the
`POST /api/v1/ingest` body.

Embedding settings (in `.env`):

```bash
EMBEDDING__MODEL=fake                 # or openai:text-embedding-3-small, azure:<deployment>, ...
EMBEDDING__DIMENSIONS=1536            # vector length, must match the model
EMBEDDING__BATCH_SIZE=100             # texts sent per API call
```

Leave `EMBEDDING__API_KEY`, `EMBEDDING__BASE_URL` and `EMBEDDING__AZURE_*`
empty to reuse the `LLM__` values when both use the same provider.

## How to swap or extend it

- **Another embedding model:** if pydantic-ai supports it, just change
  `EMBEDDING__MODEL` (install the provider's extra, e.g. `uv sync --extra google`).
  If not, subclass `EmbeddingService`, write `_embed_batch_raw()` (one batch
  in, one vector per text out), and return your class from `build_embedder()`.
  Batching and logging come from the base class.
- **Another chunking strategy:** write a function that returns a list of
  `Chunk` objects, add a branch for it in `chunk_document()`, and add its name
  to the `strategy` Literal there, to `chunk_strategy` in
  `services/ingestion_service.py` and in `api/v1/ingest.py`.

The provider keys are read by `build_provider()` from the
[LLM folder](../llm/README.md), so the chat model and embedding model work the same way.

## Files in this folder

| File | What it does |
|---|---|
| `chunker.py` | Splits text into `Chunk` objects (`chunk_document`, `chunk_fixed`, `chunk_paragraphs`) and turns them into store documents (`to_document`). |
| `embedder.py` | The `EmbeddingService` contract, the `fake` and pydantic-ai services, and `build_embedder()`. |
| `__init__.py` | Marks the folder as a package and lists the files above. |
