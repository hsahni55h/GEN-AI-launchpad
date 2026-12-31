"""Vector store: where document chunks are saved and searched.

A vector store is a database that, given a question, finds the stored text
chunks most related to it. The RAG tools (retrieval-augmented generation:
look things up first, then let the LLM answer) use it to find context.

- base.py: the VectorStore contract every store follows, plus shared helpers.
- in_memory.py: the default store, ready to use, keeps data in memory.
- azure_search.py: an unfinished example showing how to add a cloud store.

See README.md in this folder for how to use or replace it.
"""
