"""
tests/test_chunking.py
----------------------
Unit tests for src/chunking.py
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.chunking import count_tokens, chunk_paper, chunk_papers, Chunk
from src.ingestion import PaperDocument, PageContent


def make_paper(paper_id="test_2024", text="This is sample text. " * 100) -> PaperDocument:
    """Helper to create a minimal PaperDocument for testing."""
    return PaperDocument(
        paper_id=paper_id,
        filename="test.pdf",
        title="Test Paper",
        authors=["Test, Author"],
        year=2024,
        journal="Test Journal",
        abstract="Abstract",
        keywords=[],
        doi="",
        full_text=text,
        pages=[PageContent(1, text, len(text))],
        total_pages=1,
        total_chars=len(text),
    )


class TestCountTokens:
    def test_basic_count(self):
        # tiktoken cl100k_base: "tiktoken is great!" → 6 tokens
        result = count_tokens("tiktoken is great!")
        assert isinstance(result, int)
        assert result > 0

    def test_empty_string(self):
        assert count_tokens("") == 0

    def test_longer_text_has_more_tokens(self):
        short = count_tokens("Hello")
        long = count_tokens("Hello world, this is a much longer text with many more words.")
        assert long > short


class TestChunkPaper:
    def test_returns_list_of_chunks(self):
        paper = make_paper(text="Sample text. " * 200)
        chunks = chunk_paper(paper, chunk_size=256, chunk_overlap=20)
        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_chunks_are_chunk_objects(self):
        paper = make_paper(text="Sample text. " * 200)
        chunks = chunk_paper(paper, chunk_size=256)
        for chunk in chunks:
            assert isinstance(chunk, Chunk)

    def test_chunk_ids_are_unique(self):
        paper = make_paper(text="Sample text. " * 200)
        chunks = chunk_paper(paper, chunk_size=256)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_token_count_within_limit(self):
        paper = make_paper(text="Sample text. " * 500)
        chunks = chunk_paper(paper, chunk_size=256)
        for chunk in chunks:
            # Allow some overlap tolerance
            assert chunk.token_count <= 300, f"Chunk too large: {chunk.token_count}"

    def test_large_chunks_have_fewer_total(self):
        paper = make_paper(text="Sample text. " * 500)
        chunks_small = chunk_paper(paper, chunk_size=256)
        chunks_large = chunk_paper(paper, chunk_size=1024)
        assert len(chunks_large) < len(chunks_small)

    def test_empty_text_returns_empty(self):
        paper = make_paper(text="")
        chunks = chunk_paper(paper)
        assert chunks == []

    def test_metadata_contains_required_keys(self):
        paper = make_paper()
        chunks = chunk_paper(paper, chunk_size=256)
        if chunks:
            meta = chunks[0].metadata
            assert "paper_id" in meta
            assert "title" in meta
            assert "year" in meta
            assert "chunk_size_config" in meta

    def test_paper_id_in_chunk_id(self):
        paper = make_paper(paper_id="greiner_2023")
        chunks = chunk_paper(paper, chunk_size=256)
        if chunks:
            assert "greiner_2023" in chunks[0].chunk_id


class TestChunkPapers:
    def test_multiple_papers(self):
        papers = [
            make_paper(paper_id="paper_1", text="Text about agriculture. " * 100),
            make_paper(paper_id="paper_2", text="Text about food security. " * 100),
        ]
        chunks = chunk_papers(papers, chunk_size=256)
        paper_ids = {c.paper_id for c in chunks}
        assert "paper_1" in paper_ids
        assert "paper_2" in paper_ids

    def test_empty_list(self):
        chunks = chunk_papers([])
        assert chunks == []
