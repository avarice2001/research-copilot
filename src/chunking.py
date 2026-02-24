"""
src/chunking.py
---------------
Text chunking for RAG ingestion pipeline.

Uses the same approach as the course notebook:
  - tiktoken cl100k_base for token counting
  - langchain_text_splitters.RecursiveCharacterTextSplitter
  - Config 1: 256 tokens (precise factual questions)
  - Config 2: 1024 tokens (complex reasoning)
"""

import os
from dataclasses import dataclass

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion import PaperDocument

# Tokenizer (same as course notebook: GPT-4 / GPT-3.5 encoding)
_TOKENIZER = tiktoken.get_encoding("cl100k_base")

# Default chunk configs from environment
CHUNK_SIZE_SMALL = int(os.getenv("CHUNK_SIZE_SMALL", "256"))
CHUNK_SIZE_LARGE = int(os.getenv("CHUNK_SIZE_LARGE", "1024"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))


@dataclass
class Chunk:
    """A single text chunk ready for embedding and storage."""
    chunk_id: str       # e.g. "bowen_2022_learning_chunk_042"
    paper_id: str
    text: str
    token_count: int
    chunk_index: int    # position within the paper
    chunk_size_config: int  # 256 or 1024 — which config generated this
    metadata: dict      # passed directly to ChromaDB


# ── Public API ─────────────────────────────────────────────────────────────


def count_tokens(text: str) -> int:
    """
    Count tokens using tiktoken cl100k_base.
    Used as length_function in RecursiveCharacterTextSplitter.

    Example (mirrors course notebook):
        count_tokens("tiktoken is great!")  # → 6
    """
    return len(_TOKENIZER.encode(text))


def chunk_paper(
    paper: PaperDocument,
    chunk_size: int = CHUNK_SIZE_SMALL,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list:
    """
    Split a PaperDocument into Chunk objects using recursive character splitting.

    Mirrors the course notebook:
        textSplitter = RecursiveCharacterTextSplitter(
            chunk_size=256,
            chunk_overlap=20,
            length_function=tokenCounter
        )

    Args:
        paper: Ingested PaperDocument with full_text populated.
        chunk_size: Maximum tokens per chunk (256 or 1024).
        chunk_overlap: Token overlap between consecutive chunks.

    Returns:
        List of Chunk objects with deterministic IDs and metadata.
    """
    if not paper.full_text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_text(paper.full_text)
    chunks = []

    for i, text in enumerate(raw_chunks):
        text = text.strip()
        if not text:
            continue

        chunk_id = f"{paper.paper_id}_c{chunk_size}_chunk_{i:04d}"
        metadata = _build_chunk_metadata(paper, i, chunk_size)

        chunks.append(Chunk(
            chunk_id=chunk_id,
            paper_id=paper.paper_id,
            text=text,
            token_count=count_tokens(text),
            chunk_index=i,
            chunk_size_config=chunk_size,
            metadata=metadata,
        ))

    return chunks


def chunk_papers(
    papers: list,
    chunk_size: int = CHUNK_SIZE_SMALL,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list:
    """
    Chunk multiple papers. Returns a flat list of all Chunk objects.

    Args:
        papers: List of PaperDocument objects.
        chunk_size: Tokens per chunk.
        chunk_overlap: Overlap between chunks.

    Returns:
        Flat list of all Chunk objects from all papers.
    """
    all_chunks = []
    for paper in papers:
        paper_chunks = chunk_paper(paper, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        all_chunks.extend(paper_chunks)
    return all_chunks


def chunk_papers_both_configs(papers: list) -> dict:
    """
    Chunk all papers with both size configurations.

    Returns:
        Dict with keys 'small' (256 tokens) and 'large' (1024 tokens),
        each containing a list of Chunk objects.
    """
    return {
        "small": chunk_papers(papers, chunk_size=CHUNK_SIZE_SMALL),
        "large": chunk_papers(papers, chunk_size=CHUNK_SIZE_LARGE),
    }


# ── Private helpers ─────────────────────────────────────────────────────────


def _build_chunk_metadata(paper: PaperDocument, chunk_index: int, chunk_size: int) -> dict:
    """
    Build the metadata dict for ChromaDB storage.
    ChromaDB metadata values must be str, int, float, or bool.
    """
    authors_str = "; ".join(paper.authors) if paper.authors else "Unknown"
    return {
        "paper_id": paper.paper_id,
        "filename": paper.filename,
        "title": paper.title or paper.filename,
        "authors_str": authors_str,
        "year": paper.year,
        "journal": paper.journal or "",
        "doi": paper.doi or "",
        "chunk_index": chunk_index,
        "chunk_size_config": chunk_size,
    }
