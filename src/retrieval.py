"""
src/retrieval.py
----------------
Semantic retrieval from ChromaDB.

Mirrors the course notebook query pattern:
    collection.query(
        query_texts=["Does belief polarization require fake news?"]
    )["documents"]

Adds metadata filtering, source attribution, and relevance scores.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

from src.vectorstore import get_collection

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))


@dataclass
class RetrievedChunk:
    """A retrieved chunk with source attribution and relevance score."""
    chunk_id: str
    text: str
    paper_id: str
    title: str
    authors_str: str
    year: int
    journal: str
    doi: str
    chunk_index: int
    distance: float     # lower = more similar (inner product space)
    apa_citation: str   # formatted APA citation


# ── Public API ─────────────────────────────────────────────────────────────


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: Optional[dict] = None,
    collection_name: Optional[str] = None,
) -> list:
    """
    Retrieve the most relevant chunks for a query.

    Args:
        query: User query string.
        top_k: Number of chunks to return.
        filters: Optional ChromaDB where filter, e.g.:
                 {"year": {"$gte": 2020}}
                 {"paper_id": "greiner_2023"}
        collection_name: Override default collection name.

    Returns:
        List of RetrievedChunk ordered by relevance (best first).
    """
    kwargs = {}
    if collection_name:
        kwargs["collection_name"] = collection_name

    collection = get_collection(**kwargs)

    query_kwargs = {
        "query_texts": [query],
        "n_results": min(top_k, max(1, collection.count())),
        "include": ["documents", "metadatas", "distances"],
    }
    if filters:
        query_kwargs["where"] = filters

    try:
        results = collection.query(**query_kwargs)
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return []

    chunks = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for doc, meta, dist, chunk_id in zip(documents, metadatas, distances, ids):
        apa = _format_apa_citation(meta)
        chunks.append(RetrievedChunk(
            chunk_id=chunk_id,
            text=doc,
            paper_id=meta.get("paper_id", ""),
            title=meta.get("title", ""),
            authors_str=meta.get("authors_str", ""),
            year=meta.get("year", 0),
            journal=meta.get("journal", ""),
            doi=meta.get("doi", ""),
            chunk_index=meta.get("chunk_index", 0),
            distance=dist,
            apa_citation=apa,
        ))

    return chunks


def retrieve_by_paper(
    query: str,
    paper_id: str,
    top_k: int = DEFAULT_TOP_K,
) -> list:
    """Retrieve chunks filtered to a specific paper."""
    return retrieve(query, top_k=top_k, filters={"paper_id": paper_id})


def retrieve_by_year_range(
    query: str,
    year_min: int,
    year_max: int,
    top_k: int = DEFAULT_TOP_K,
) -> list:
    """Retrieve chunks filtered by publication year range."""
    return retrieve(
        query,
        top_k=top_k,
        filters={"year": {"$gte": year_min, "$lte": year_max}},
    )


def format_context_for_prompt(chunks: list) -> str:
    """
    Format retrieved chunks into a context string for LLM prompts.

    Args:
        chunks: List of RetrievedChunk objects.

    Returns:
        Formatted context string with source attribution.
    """
    if not chunks:
        return "No relevant context found."

    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}: {chunk.title} ({chunk.year})]\n{chunk.text}"
        )

    return "\n\n---\n\n".join(parts)


# ── Private helpers ─────────────────────────────────────────────────────────


def _format_apa_citation(meta: dict) -> str:
    """Format metadata into an APA 7th edition citation string."""
    authors_str = meta.get("authors_str", "Unknown")
    year = meta.get("year", "n.d.")
    title = meta.get("title", "Untitled")
    journal = meta.get("journal", "")
    doi = meta.get("doi", "")

    # Format authors: "Last, F., & Last, F."
    authors_list = [a.strip() for a in authors_str.split(";") if a.strip()]
    if not authors_list:
        authors_formatted = "Unknown"
    elif len(authors_list) == 1:
        authors_formatted = authors_list[0]
    elif len(authors_list) <= 7:
        authors_formatted = ", ".join(authors_list[:-1]) + ", & " + authors_list[-1]
    else:
        authors_formatted = ", ".join(authors_list[:6]) + "... " + authors_list[-1]

    citation = f"{authors_formatted} ({year}). {title}."
    if journal:
        citation += f" *{journal}*."
    if doi:
        citation += f" https://doi.org/{doi}"

    return citation
