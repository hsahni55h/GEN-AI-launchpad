"""RAG: the pieces that prepare documents so the LLM can look things up.

RAG (retrieval-augmented generation) means: find the parts of your documents
that relate to a question, then give them to the LLM so it can answer from them.

    Adding a document:  text -> chunker.py -> embedder.py -> vector store
    Answering:          question -> vector store search -> LLM answers with the found chunks

- chunker.py: splits a long text into small overlapping pieces (chunks).
- embedder.py: turns text into embeddings (lists of numbers that capture meaning).

services/ingestion_service.py joins these steps into one call used by the API.
"""
