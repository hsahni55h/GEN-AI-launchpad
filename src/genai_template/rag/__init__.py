"""RAG (Retrieval-Augmented Generation) utilities.

This package provides the building blocks for a complete RAG pipeline:

    ┌─────────────────────────────────────────────────────┐
    │  INGESTION (left half of the RAG pipeline)          │
    │                                                     │
    │  Raw text                                           │
    │      → chunker.py  (split into overlapping chunks) │
    │      → embedder.py (convert each chunk to vector)  │
    │      → VectorStore.upsert()                        │
    └─────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────┐
    │  RETRIEVAL (right half of the RAG pipeline)         │
    │                                                     │
    │  User question                                      │
    │      → embedder.py (embed the query)                │
    │      → VectorStore.search() (find similar chunks)  │
    │      → LLM generates answer with context           │
    └─────────────────────────────────────────────────────┘

Modules:
    chunker  — split documents into overlapping text chunks
    embedder — convert text to embedding vectors (any pydantic-ai provider, or fake)

The IngestionService in services/ingestion_service.py wires these together
into a single end-to-end pipeline callable from the API layer.
"""
