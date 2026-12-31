"""Text chunking — split documents into overlapping pieces for the vector store.

───────────────────────────────────────────────────────────────────────────────
WHY CHUNKING MATTERS
───────────────────────────────────────────────────────────────────────────────
Embedding models have a token limit (typically 512-8192 tokens).  A long
document like a PDF or a web page must be split into smaller pieces before
embedding.  Those pieces — "chunks" — are what gets stored in the vector store
and retrieved when a user asks a question.

Good chunking directly impacts RAG quality:
  • Chunks too large  → embeddings are diluted (low relevance scores)
  • Chunks too small  → chunks lack context (LLM can't answer from them)
  • No overlap        → questions spanning chunk boundaries get missed
  • Good overlap      → each chunk shares some text with its neighbours,
                        ensuring boundary content is always retrievable

───────────────────────────────────────────────────────────────────────────────
STRATEGIES
───────────────────────────────────────────────────────────────────────────────
  fixed      — Split every chunk_size characters with overlap.  Fast,
               predictable, works well for any document type.  Best default.

  paragraph  — Split on paragraph boundaries (double newlines).  Produces
               semantically coherent chunks for prose documents (articles,
               policies, documentation).  Less predictable chunk sizes.

───────────────────────────────────────────────────────────────────────────────
CHOOSING CHUNK SIZE AND OVERLAP
───────────────────────────────────────────────────────────────────────────────
A good starting point:
    chunk_size   = 512  characters (~128 tokens)
    chunk_overlap = 64  characters (~16 tokens, ~12% of chunk)

For technical documentation with code:
    chunk_size   = 1024 (code blocks need more context)
    chunk_overlap = 128

For short FAQ-style documents:
    chunk_size   = 256  (each answer fits in one chunk)
    chunk_overlap = 32

Rule of thumb: overlap should be 10-15% of chunk_size so boundary content
is always covered by at least one chunk.

───────────────────────────────────────────────────────────────────────────────
USAGE
───────────────────────────────────────────────────────────────────────────────
    from genai_template.rag.chunker import chunk_document

    chunks = chunk_document(
        text="Long document text here...",
        strategy="fixed",
        chunk_size=512,
        chunk_overlap=64,
    )
    for chunk in chunks:
        print(f"Chunk {chunk.index}: {chunk.text[:80]}...")
        print(f"  chars {chunk.char_start}-{chunk.char_end}, ~{chunk.token_estimate} tokens")
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from genai_template.memory.token_utils import estimate_tokens
from genai_template.observability.logging import get_logger

logger = get_logger(__name__)


# ─── Chunk model ─────────────────────────────────────────────────────────────
@dataclass
class Chunk:
    """A single text chunk ready for embedding and storage.

    Attributes:
        text:           The actual text content of this chunk.
        index:          Zero-based position of this chunk within the document.
                        Useful for reconstructing document order.
        char_start:     Character offset in the original document where this
                        chunk begins.  Use for highlighting source passages.
        char_end:       Character offset where this chunk ends (exclusive).
        token_estimate: Approximate token count (4 chars ≈ 1 token).
                        Use to check if a chunk fits within your model's limit.
    """

    text: str
    index: int
    char_start: int
    char_end: int
    token_estimate: int

    def to_document(self, source: str, extra_metadata: dict | None = None) -> dict:  # type: ignore[type-arg]
        """Convert this chunk into a document dict ready for VectorStore.upsert().

        Args:
            source: The origin of the document (filename, URL, etc.).
                    Stored as metadata so you can filter by source later.
            extra_metadata: Any additional key-value pairs to store alongside
                    the chunk (e.g. document title, author, section heading).
                    They cannot replace the built-in fields (source,
                    chunk_index, char_start, char_end, token_estimate).

        Returns:
            A dict with "content" and metadata fields that VectorStore.upsert()
            accepts.

        Example:
            doc = chunk.to_document("policy.pdf", {"doc_type": "policy"})
            await vector_store.upsert([doc])
        """
        # Extra metadata goes first, so it can never overwrite the fields
        # below: "source" is what delete and re-ingest rely on.
        metadata: dict = {  # type: ignore[type-arg]
            **(extra_metadata or {}),
            "source": source,
            "chunk_index": self.index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "token_estimate": self.token_estimate,
        }

        return {"content": self.text, **metadata}


# ─── Strategy: fixed-size ────────────────────────────────────────────────────
def chunk_fixed(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Split text into fixed-size character chunks with overlap.

    This is the most reliable general-purpose chunking strategy.  It
    produces a predictable number of chunks regardless of document structure.

    The overlap means each chunk shares `chunk_overlap` characters with
    the previous chunk.  This ensures content near chunk boundaries can
    always be found.

    Args:
        text:          The full document text to chunk.
        chunk_size:    Target character length for each chunk.  Default 512.
        chunk_overlap: How many characters to repeat at the start of each
                       new chunk.  Default 64 (≈12% of chunk_size).

    Returns:
        List of Chunk objects in document order.  Returns [] for empty text.

    Example:
        chunks = chunk_fixed("A very long document...", chunk_size=512, chunk_overlap=64)
    """
    text = text.strip()
    if not text:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})"
        )

    chunks: list[Chunk] = []
    start = 0
    index = 0
    step = chunk_size - chunk_overlap  # how far to advance after each chunk

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:  # skip whitespace-only chunks
            chunks.append(
                Chunk(
                    text=chunk_text,
                    index=index,
                    char_start=start,
                    char_end=end,
                    token_estimate=estimate_tokens(chunk_text),
                )
            )
            index += 1

        start += step

    logger.debug(
        "Fixed chunking complete",
        chunk_count=len(chunks),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        total_chars=len(text),
    )
    return chunks


# ─── Strategy: paragraph ─────────────────────────────────────────────────────
def chunk_paragraphs(
    text: str,
    max_chunk_size: int = 1024,
    chunk_overlap: int = 0,
) -> list[Chunk]:
    """Split text on paragraph boundaries (double newlines).

    Paragraphs are natural semantic units — each chunk corresponds to one
    or more complete paragraphs, so the LLM gets coherent context.

    Long paragraphs that exceed max_chunk_size are split using chunk_fixed()
    to prevent oversized chunks.

    Short consecutive paragraphs are merged together until they approach
    max_chunk_size, so the store isn't flooded with 1-sentence chunks.

    Args:
        text:           The full document text to chunk.
        max_chunk_size: Maximum characters per chunk.  Paragraphs longer than
                        this are split further with chunk_fixed().  Default 1024.
        chunk_overlap:  Characters of overlap when a paragraph has to be split
                        internally with chunk_fixed().  Default 0.

    Returns:
        List of Chunk objects in document order.

    Example:
        chunks = chunk_paragraphs(article_text, max_chunk_size=800)
    """
    text = text.strip()
    if not text:
        return []

    # Split into raw paragraphs on double (or more) newlines
    raw_paragraphs = re.split(r"\n{2,}", text)
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    index = 0
    current_pos = 0  # track character position in original text

    # Buffer: accumulate short paragraphs until we hit max_chunk_size
    buffer_text = ""
    buffer_start = 0

    def _flush_buffer(buf_text: str, buf_start: int) -> list[Chunk]:
        """Emit one chunk from the accumulated buffer."""
        nonlocal index
        if not buf_text.strip():
            return []
        chunk = Chunk(
            text=buf_text.strip(),
            index=index,
            char_start=buf_start,
            char_end=buf_start + len(buf_text),
            token_estimate=estimate_tokens(buf_text),
        )
        index += 1
        return [chunk]

    for para in paragraphs:
        # Find character position of this paragraph in the original text
        para_start = text.find(para, current_pos)
        if para_start == -1:
            para_start = current_pos
        current_pos = para_start + len(para)

        if len(para) > max_chunk_size:
            # Flush the buffer first, then split this long paragraph
            if buffer_text:
                chunks.extend(_flush_buffer(buffer_text, buffer_start))
                buffer_text = ""

            # Split the oversized paragraph with fixed chunking
            sub_chunks = chunk_fixed(para, chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)
            for sub in sub_chunks:
                sub.index = index
                sub.char_start += para_start
                sub.char_end += para_start
                chunks.append(sub)
                index += 1

        elif len(buffer_text) + len(para) + 2 > max_chunk_size:
            # Adding this paragraph would overflow — flush and start fresh
            if buffer_text:
                chunks.extend(_flush_buffer(buffer_text, buffer_start))
            buffer_text = para
            buffer_start = para_start

        else:
            # Accumulate into buffer
            if buffer_text:
                buffer_text += "\n\n" + para
            else:
                buffer_text = para
                buffer_start = para_start

    # Flush any remaining buffer
    if buffer_text:
        chunks.extend(_flush_buffer(buffer_text, buffer_start))

    logger.debug(
        "Paragraph chunking complete",
        chunk_count=len(chunks),
        paragraph_count=len(paragraphs),
        max_chunk_size=max_chunk_size,
    )
    return chunks


# ─── Dispatcher ──────────────────────────────────────────────────────────────
def chunk_document(
    text: str,
    strategy: Literal["fixed", "paragraph"] = "fixed",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Split a document into chunks using the specified strategy.

    This is the main entry point for the chunker.  The IngestionService
    calls this function — you rarely need to call the individual strategy
    functions directly.

    Args:
        text:          Full document text.
        strategy:      "fixed" (default) or "paragraph".
                       See module docstring for guidance on which to choose.
        chunk_size:    Target characters per chunk (fixed strategy) or maximum
                       characters per paragraph group (paragraph strategy).
        chunk_overlap: Overlap between consecutive chunks in characters.

    Returns:
        Ordered list of Chunk objects ready for embedding and upsert.

    Raises:
        ValueError: If strategy is not recognised.

    Example:
        chunks = chunk_document(pdf_text, strategy="paragraph", chunk_size=800)
        docs = [c.to_document("report.pdf") for c in chunks]
        await vector_store.upsert(docs)
    """
    if not text or not text.strip():
        logger.debug("chunk_document called with empty text — returning []")
        return []

    if strategy == "fixed":
        return chunk_fixed(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif strategy == "paragraph":
        return chunk_paragraphs(text, max_chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy!r}. Use 'fixed' or 'paragraph'.")
