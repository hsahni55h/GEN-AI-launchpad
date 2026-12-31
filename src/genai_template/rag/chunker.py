"""Split a long document into small overlapping pieces (chunks).

What it is:
    Embedding models and LLM prompts can only take a limited amount of text,
    measured in tokens (pieces of words; about 4 characters each). So a long
    document is cut into chunks before it is stored. A search then returns the
    few chunks that match a question, not the whole document.

    Chunk size matters: too big and a chunk mixes many topics, so it matches
    poorly; too small and it lacks the context the LLM needs. Overlap (repeating
    a little text between neighbouring chunks) keeps a sentence that falls on a
    boundary findable.

When to use it:
    Whenever you add a document to the vector store. Pick a strategy:
    - "fixed" (default): cut every chunk_size characters. Predictable, works for
      any text.
    - "paragraph": cut at blank lines and group short paragraphs. Better for
      prose such as articles and policies.
    Good start: chunk_size=512, chunk_overlap=64 (overlap about 10-15% of size).

How to use it:
    from genai_template.rag.chunker import chunk_document

    chunks = chunk_document(text, strategy="fixed", chunk_size=512, chunk_overlap=64)
    docs = [c.to_document("policy.pdf") for c in chunks]
    await vector_store.upsert(docs)

How to change it:
    Add a function that returns a list of Chunk objects, then add a branch for
    it in chunk_document(). Also add the new name to the `strategy` Literal
    here and to chunk_strategy in services/ingestion_service.py and
    api/v1/ingest.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from genai_template.memory.token_utils import estimate_tokens
from genai_template.observability.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """One piece of a document, ready to be stored.

    Attributes:
        text: The chunk's text.
        index: Position of the chunk in the document, starting at 0.
        char_start: Where the chunk starts in the original text (character
            offset). Handy for highlighting the source passage.
        char_end: Where the chunk ends (exclusive).
        token_estimate: Rough token count (about 4 characters per token).
    """

    text: str
    index: int
    char_start: int
    char_end: int
    token_estimate: int

    def to_document(
        self, source: str, extra_metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return this chunk as a dict that VectorStore.upsert() accepts.

        Args:
            source: Where the document came from (file name, URL). The store
                uses it to list and delete documents later.
            extra_metadata: Extra fields to save with the chunk, such as a
                title or author. They cannot replace the built-in fields
                (source, chunk_index, char_start, char_end, token_estimate).

        Example:
            doc = chunk.to_document("policy.pdf", {"doc_type": "policy"})
            await vector_store.upsert([doc])
        """
        # Extra metadata goes first so it can't overwrite the fields below;
        # deleting and re-adding a document rely on "source".
        metadata: dict[str, Any] = {
            **(extra_metadata or {}),
            "source": source,
            "chunk_index": self.index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "token_estimate": self.token_estimate,
        }

        return {"content": self.text, **metadata}


def chunk_fixed(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Cut text into chunks of chunk_size characters that overlap a little.

    Each chunk repeats the last chunk_overlap characters of the one before, so
    text near a cut is in at least one whole chunk. Empty text gives [].

    Raises:
        ValueError: If chunk_overlap is not smaller than chunk_size.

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
    step = chunk_size - chunk_overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:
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


def chunk_paragraphs(
    text: str,
    max_chunk_size: int = 1024,
    chunk_overlap: int = 0,
) -> list[Chunk]:
    """Cut text at blank lines, so each chunk holds whole paragraphs.

    Short paragraphs next to each other are joined until the next one would
    pass max_chunk_size, so the store isn't filled with one-line chunks. A
    paragraph longer than max_chunk_size is cut with chunk_fixed(), using
    chunk_overlap.

    Example:
        chunks = chunk_paragraphs(article_text, max_chunk_size=800)
    """
    text = text.strip()
    if not text:
        return []

    raw_paragraphs = re.split(r"\n{2,}", text)
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    index = 0
    current_pos = 0

    # Short paragraphs collect here until adding one more would be too long.
    buffer_text = ""
    buffer_start = 0

    def _flush_buffer(buf_text: str, buf_start: int) -> list[Chunk]:
        """Turn the collected paragraphs into one chunk."""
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
        # Find where the paragraph starts. Searching from the previous one's end
        # keeps a repeated paragraph from matching an earlier copy.
        para_start = text.find(para, current_pos)
        if para_start == -1:
            para_start = current_pos
        current_pos = para_start + len(para)

        if len(para) > max_chunk_size:
            # Save the collected paragraphs first to keep chunks in order.
            if buffer_text:
                chunks.extend(_flush_buffer(buffer_text, buffer_start))
                buffer_text = ""

            sub_chunks = chunk_fixed(para, chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)
            for sub in sub_chunks:
                sub.index = index
                sub.char_start += para_start
                sub.char_end += para_start
                chunks.append(sub)
                index += 1

        elif len(buffer_text) + len(para) + 2 > max_chunk_size:
            # Too long with this paragraph added (+2 for the blank line between):
            # save what we have and start a new chunk with this paragraph.
            if buffer_text:
                chunks.extend(_flush_buffer(buffer_text, buffer_start))
            buffer_text = para
            buffer_start = para_start

        else:
            if buffer_text:
                buffer_text += "\n\n" + para
            else:
                buffer_text = para
                buffer_start = para_start

    if buffer_text:
        chunks.extend(_flush_buffer(buffer_text, buffer_start))

    logger.debug(
        "Paragraph chunking complete",
        chunk_count=len(chunks),
        paragraph_count=len(paragraphs),
        max_chunk_size=max_chunk_size,
    )
    return chunks


def chunk_document(
    text: str,
    strategy: Literal["fixed", "paragraph"] = "fixed",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Split a document into chunks with the chosen strategy.

    This is the function to call; IngestionService uses it. Empty text gives [].

    Args:
        text: The whole document text.
        strategy: "fixed" or "paragraph" (see the top of this file).
        chunk_size: Characters per chunk ("fixed") or the most characters per
            chunk ("paragraph").
        chunk_overlap: Characters repeated between neighbouring chunks.

    Raises:
        ValueError: If strategy is unknown, or chunk_overlap is not smaller
            than chunk_size.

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
