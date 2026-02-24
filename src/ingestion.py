"""
src/ingestion.py
----------------
PDF ingestion pipeline for academic papers.

Uses pypdf to extract text page-by-page and cross-references
papers/paper_catalog.json for metadata.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pypdf import PdfReader

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
PAPERS_DIR = BASE_DIR / "papers"
CATALOG_PATH = PAPERS_DIR / "paper_catalog.json"


@dataclass
class PageContent:
    """Represents a single page of a PDF."""
    page_number: int   # 1-based
    text: str
    char_count: int


@dataclass
class PaperDocument:
    """Fully ingested academic paper ready for chunking."""
    paper_id: str
    filename: str
    title: str
    authors: list
    year: int
    journal: str
    abstract: str
    keywords: list
    doi: str
    full_text: str
    pages: list
    total_pages: int
    total_chars: int


# ── Public API ─────────────────────────────────────────────────────────────


def load_pdf(pdf_path, metadata: Optional[dict] = None) -> PaperDocument:
    """
    Load a single PDF and return a PaperDocument.

    Args:
        pdf_path: Path to the .pdf file.
        metadata: Optional dict with title, authors, year, journal, abstract, keywords, doi.

    Returns:
        PaperDocument with full text and per-page content.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages = []
    full_text_parts = []

    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            logger.warning(f"Could not extract page {i+1} of {pdf_path.name}: {e}")
            text = ""

        text = text.strip()
        pages.append(PageContent(
            page_number=i + 1,
            text=text,
            char_count=len(text)
        ))
        if text:
            full_text_parts.append(text)

    full_text = "\n\n".join(full_text_parts)

    if not full_text.strip():
        logger.warning(f"No extractable text in {pdf_path.name}")

    # Extract PDF metadata fallback
    pdf_meta = _extract_pdf_metadata(reader)

    meta = metadata or {}
    title = meta.get("title") or pdf_meta.get("title") or pdf_path.stem
    authors = meta.get("authors") or _parse_authors(pdf_meta.get("author", ""))
    year = meta.get("year") or _infer_year_from_filename(pdf_path.name)
    journal = meta.get("journal") or pdf_meta.get("subject") or ""
    abstract = meta.get("abstract") or _extract_abstract(full_text)
    keywords = meta.get("keywords") or []
    doi = meta.get("doi") or _extract_doi(full_text)
    paper_id = meta.get("id") or build_paper_id(authors, year, title)

    return PaperDocument(
        paper_id=paper_id,
        filename=pdf_path.name,
        title=title,
        authors=authors,
        year=year,
        journal=journal,
        abstract=abstract,
        keywords=keywords,
        doi=doi,
        full_text=full_text,
        pages=pages,
        total_pages=len(pages),
        total_chars=len(full_text),
    )


def load_all_papers(papers_dir=None) -> list:
    """
    Load all PDFs found in papers_dir, using catalog metadata when available.

    Returns:
        List of PaperDocument objects.
    """
    if papers_dir is None:
        papers_dir = PAPERS_DIR
    papers_dir = Path(papers_dir)
    catalog = load_catalog()
    catalog_by_filename = {p["filename"]: p for p in catalog.get("papers", [])}

    documents = []
    pdf_files = list(papers_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files in {papers_dir}")

    for pdf_path in pdf_files:
        meta = catalog_by_filename.get(pdf_path.name)
        try:
            doc = load_pdf(pdf_path, metadata=meta)
            documents.append(doc)
            logger.info(f"Loaded: {pdf_path.name} ({doc.total_pages} pages, {doc.total_chars:,} chars)")
        except Exception as e:
            logger.error(f"Failed to load {pdf_path.name}: {e}")

    return documents


def load_catalog() -> dict:
    """Load paper_catalog.json. Returns empty structure if not found."""
    if not CATALOG_PATH.exists():
        return {"papers": []}
    with open(CATALOG_PATH, encoding="utf-8") as f:
        return json.load(f)


def update_catalog(paper_doc: PaperDocument) -> None:
    """Upsert a PaperDocument into paper_catalog.json."""
    catalog = load_catalog()
    papers = catalog.get("papers", [])

    existing_ids = [p["id"] for p in papers]
    entry = {
        "id": paper_doc.paper_id,
        "filename": paper_doc.filename,
        "title": paper_doc.title,
        "authors": paper_doc.authors,
        "year": paper_doc.year,
        "journal": paper_doc.journal,
        "abstract": paper_doc.abstract[:500] if paper_doc.abstract else "",
        "keywords": paper_doc.keywords,
        "doi": paper_doc.doi,
        "ingested": True,
        "total_pages": paper_doc.total_pages,
        "total_chars": paper_doc.total_chars,
    }

    if paper_doc.paper_id in existing_ids:
        idx = existing_ids.index(paper_doc.paper_id)
        papers[idx] = entry
    else:
        papers.append(entry)

    catalog["papers"] = papers
    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)


def get_paper_by_id(paper_id: str) -> Optional[dict]:
    """Retrieve a paper entry from the catalog by ID."""
    catalog = load_catalog()
    for paper in catalog.get("papers", []):
        if paper.get("id") == paper_id:
            return paper
    return None


def build_paper_id(authors: list, year: int, title: str) -> str:
    """
    Generate a deterministic, filesystem-safe paper ID.
    Example: ["Bowen, Renee"], 2022, "Learning from Shared News" → "bowen_2022_learning"
    """
    first_author = ""
    if authors:
        # Take last name of first author
        first = authors[0] if isinstance(authors, list) else authors
        parts = re.split(r"[,\s]+", str(first))
        first_author = parts[0].lower() if parts else "unknown"

    title_word = ""
    if title:
        words = re.sub(r"[^\w\s]", "", title).split()
        stop_words = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "with"}
        for w in words:
            if w.lower() not in stop_words:
                title_word = w.lower()
                break

    paper_id = re.sub(r"[^\w_]", "", f"{first_author}_{year}_{title_word}")
    return paper_id or f"paper_{year}"


# ── Private helpers ─────────────────────────────────────────────────────────


def _extract_pdf_metadata(reader: PdfReader) -> dict:
    """Extract metadata from PDF XMP/Info fields."""
    result = {"title": "", "author": "", "subject": ""}
    try:
        info = reader.metadata
        if info:
            result["title"] = getattr(info, "title", "") or ""
            result["author"] = getattr(info, "author", "") or ""
            result["subject"] = getattr(info, "subject", "") or ""
    except Exception:
        pass
    return result


def _parse_authors(author_str: str) -> list:
    """Split author string into list."""
    if not author_str:
        return []
    # Handle semicolon or comma separation
    if ";" in author_str:
        return [a.strip() for a in author_str.split(";") if a.strip()]
    return [author_str.strip()]


def _infer_year_from_filename(filename: str) -> int:
    """Extract year from filename pattern like 'author_2023.pdf'."""
    match = re.search(r"_(\d{4})[._&]", filename)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d{4})", filename)
    if match:
        y = int(match.group(1))
        if 1990 <= y <= 2030:
            return y
    return 2000


def _extract_abstract(text: str) -> str:
    """Try to extract abstract from text."""
    if not text:
        return ""
    # Look for "Abstract" section
    match = re.search(
        r"(?i)\babstract\b[:\s]*\n?(.*?)(?:\n\n|\n(?:keywords|introduction|1\s*\.|background))",
        text,
        re.DOTALL
    )
    if match:
        abstract = match.group(1).strip()
        return abstract[:1000]
    return ""


def _extract_doi(text: str) -> str:
    """Extract DOI from text."""
    match = re.search(r"(?i)doi[:\s]*(10\.\d{4,}/\S+)", text)
    if match:
        return match.group(1).rstrip(".,)")
    return ""
