"""
tests/test_ingestion.py
-----------------------
Unit tests for src/ingestion.py
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.ingestion import (
    PaperDocument,
    PageContent,
    build_paper_id,
    load_catalog,
    update_catalog,
    _extract_abstract,
    _extract_doi,
    _infer_year_from_filename,
    _parse_authors,
)


class TestBuildPaperId:
    def test_standard_case(self):
        result = build_paper_id(["Bowen, Renee"], 2022, "Learning from Shared News")
        assert "bowen" in result
        assert "2022" in result
        assert "learning" in result

    def test_empty_authors(self):
        result = build_paper_id([], 2020, "Some Title")
        assert "2020" in result

    def test_special_characters_removed(self):
        result = build_paper_id(["O'Brien, John"], 2021, "Test Paper!")
        assert all(c.isalnum() or c == "_" for c in result)

    def test_deterministic(self):
        result1 = build_paper_id(["Smith, Jane"], 2023, "Climate Change")
        result2 = build_paper_id(["Smith, Jane"], 2023, "Climate Change")
        assert result1 == result2


class TestExtractAbstract:
    def test_extracts_abstract(self):
        text = "Title\n\nAbstract\nThis paper studies farming methods.\n\nKeywords: farming, methods"
        result = _extract_abstract(text)
        assert "farming" in result.lower()

    def test_empty_text(self):
        result = _extract_abstract("")
        assert result == ""

    def test_no_abstract_section(self):
        result = _extract_abstract("This is just body text without an abstract.")
        assert isinstance(result, str)


class TestExtractDoi:
    def test_extracts_doi(self):
        text = "Published in Nature. DOI: 10.1038/s41586-023-01234-5"
        result = _extract_doi(text)
        assert result == "10.1038/s41586-023-01234-5"

    def test_no_doi(self):
        result = _extract_doi("No DOI in this text.")
        assert result == ""


class TestInferYear:
    def test_standard_filename(self):
        assert _infer_year_from_filename("bowen_2022_paper.pdf") == 2022

    def test_ampersand_filename(self):
        assert _infer_year_from_filename("broch&vedel_2011.pdf") == 2011

    def test_no_year(self):
        result = _infer_year_from_filename("paper_without_year.pdf")
        assert isinstance(result, int)


class TestParseAuthors:
    def test_single_author(self):
        result = _parse_authors("Smith, Jane")
        assert result == ["Smith, Jane"]

    def test_semicolon_separated(self):
        result = _parse_authors("Smith, Jane; Doe, John")
        assert len(result) == 2

    def test_empty_string(self):
        result = _parse_authors("")
        assert result == []


class TestUpdateCatalog:
    def test_update_catalog_writes_file(self, tmp_path, monkeypatch):
        """Test that update_catalog writes to the catalog file."""
        import src.ingestion as ingestion_module

        # Redirect catalog path to temp dir
        catalog_path = tmp_path / "paper_catalog.json"
        monkeypatch.setattr(ingestion_module, "CATALOG_PATH", catalog_path)
        monkeypatch.setattr(ingestion_module, "PAPERS_DIR", tmp_path)

        doc = PaperDocument(
            paper_id="test_2024_paper",
            filename="test.pdf",
            title="Test Paper",
            authors=["Test, Author"],
            year=2024,
            journal="Test Journal",
            abstract="Abstract text",
            keywords=["test"],
            doi="10.1234/test",
            full_text="Full text content",
            pages=[],
            total_pages=5,
            total_chars=100,
        )

        update_catalog(doc)
        assert catalog_path.exists()

        with open(catalog_path) as f:
            catalog = json.load(f)

        paper_ids = [p["id"] for p in catalog["papers"]]
        assert "test_2024_paper" in paper_ids
