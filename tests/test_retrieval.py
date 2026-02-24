"""
tests/test_retrieval.py
-----------------------
Unit tests for src/retrieval.py
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.retrieval import (
    RetrievedChunk,
    _format_apa_citation,
    format_context_for_prompt,
)


def make_chunk(
    paper_id="greiner_2023",
    title="Test Paper",
    year=2023,
    authors_str="Greiner, A.",
    journal="Test Journal",
    doi="10.1234/test",
    text="This is relevant text about agricultural technology adoption.",
    distance=0.1,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{paper_id}_chunk_0001",
        text=text,
        paper_id=paper_id,
        title=title,
        authors_str=authors_str,
        year=year,
        journal=journal,
        doi=doi,
        chunk_index=0,
        distance=distance,
        apa_citation=_format_apa_citation({
            "authors_str": authors_str,
            "year": year,
            "title": title,
            "journal": journal,
            "doi": doi,
        }),
    )


class TestFormatApaCitation:
    def test_single_author(self):
        meta = {"authors_str": "Smith, John", "year": 2022, "title": "A Test Paper",
                "journal": "Nature", "doi": "10.1234/test"}
        result = _format_apa_citation(meta)
        assert "Smith, John" in result
        assert "2022" in result
        assert "A Test Paper" in result

    def test_two_authors(self):
        meta = {"authors_str": "Smith, John; Doe, Jane", "year": 2020,
                "title": "Collaborative Work", "journal": "", "doi": ""}
        result = _format_apa_citation(meta)
        assert "&" in result
        assert "2020" in result

    def test_many_authors(self):
        authors = "; ".join([f"Author{i}, Name{i}" for i in range(10)])
        meta = {"authors_str": authors, "year": 2021,
                "title": "Big Study", "journal": "", "doi": ""}
        result = _format_apa_citation(meta)
        assert "2021" in result
        assert "..." in result  # et al abbreviation

    def test_doi_included(self):
        meta = {"authors_str": "Test, A.", "year": 2023,
                "title": "Paper", "journal": "", "doi": "10.9999/xyz"}
        result = _format_apa_citation(meta)
        assert "10.9999/xyz" in result

    def test_no_doi_no_journal(self):
        meta = {"authors_str": "Unknown", "year": 2019,
                "title": "Minimal", "journal": "", "doi": ""}
        result = _format_apa_citation(meta)
        assert "2019" in result
        assert "Minimal" in result


class TestFormatContextForPrompt:
    def test_empty_chunks(self):
        result = format_context_for_prompt([])
        assert "No relevant context" in result

    def test_single_chunk(self):
        chunk = make_chunk()
        result = format_context_for_prompt([chunk])
        assert "Source 1" in result
        assert "Test Paper" in result
        assert "2023" in result

    def test_multiple_chunks(self):
        chunks = [
            make_chunk(paper_id="paper1", title="Paper One"),
            make_chunk(paper_id="paper2", title="Paper Two"),
        ]
        result = format_context_for_prompt(chunks)
        assert "Source 1" in result
        assert "Source 2" in result
        assert "Paper One" in result
        assert "Paper Two" in result

    def test_separator_between_chunks(self):
        chunks = [make_chunk(), make_chunk(paper_id="paper2")]
        result = format_context_for_prompt(chunks)
        assert "---" in result


class TestRetrievedChunk:
    def test_chunk_fields(self):
        chunk = make_chunk()
        assert chunk.paper_id == "greiner_2023"
        assert chunk.year == 2023
        assert isinstance(chunk.apa_citation, str)
        assert len(chunk.apa_citation) > 0
