"""
src/vectorstore.py
------------------
ChromaDB collection management.

Mirrors the course notebook:
    chromaClient = chromadb.PersistentClient()
    collection = chromaClient.create_collection(
        name="research_papers",
        embedding_function=openaiEmbedding,
        metadata={"hnsw:space": "ip"}   # inner product / cosine
    )
"""

import logging
import os
from functools import lru_cache
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from src.chunking import Chunk
from src.embedding import get_embedding_function

load_dotenv()

logger = logging.getLogger(__name__)

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "research_papers")
CHROMA_BATCH_SIZE = 200  # safe batch size: 200 * 1024 tokens = ~200K < 300K API limit


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.PersistentClient:
    """
    Return cached ChromaDB PersistentClient.
    Data persisted to CHROMA_PERSIST_DIR.
    """
    persist_dir = Path(CHROMA_PERSIST_DIR)
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection(collection_name: str = COLLECTION_NAME):
    """
    Get or create the ChromaDB collection.
    Uses inner-product distance (hnsw:space=ip) matching course notebook.

    Returns:
        ChromaDB Collection object.
    """
    client = get_chroma_client()
    embedding_fn = get_embedding_function()

    try:
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )
    except Exception:
        collection = client.create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "ip"},
        )

    return collection


def add_chunks(chunks: list, collection_name: str = COLLECTION_NAME) -> int:
    """
    Add Chunk objects to ChromaDB using upsert semantics.
    Processes in batches to avoid memory issues.

    Args:
        chunks: List of Chunk objects from chunking.py.

    Returns:
        Number of chunks successfully added.
    """
    if not chunks:
        return 0

    collection = get_collection(collection_name)
    total_added = 0

    for i in range(0, len(chunks), CHROMA_BATCH_SIZE):
        batch = chunks[i:i + CHROMA_BATCH_SIZE]
        ids = [c.chunk_id for c in batch]
        documents = [c.text for c in batch]
        metadatas = [c.metadata for c in batch]

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        total_added += len(batch)
        logger.info(f"Upserted batch {i // CHROMA_BATCH_SIZE + 1}: {len(batch)} chunks")

    return total_added


def delete_paper_chunks(paper_id: str, collection_name: str = COLLECTION_NAME) -> int:
    """
    Remove all chunks belonging to a specific paper.

    Args:
        paper_id: Paper identifier matching chunk metadata.

    Returns:
        Number of chunks deleted.
    """
    collection = get_collection(collection_name)
    results = collection.get(where={"paper_id": paper_id})
    ids_to_delete = results.get("ids", [])

    if ids_to_delete:
        collection.delete(ids=ids_to_delete)
        logger.info(f"Deleted {len(ids_to_delete)} chunks for paper '{paper_id}'")

    return len(ids_to_delete)


def get_collection_stats(collection_name: str = COLLECTION_NAME) -> dict:
    """
    Return statistics about the current collection.

    Returns:
        Dict with total_chunks, papers_indexed, paper_chunk_counts.
    """
    collection = get_collection(collection_name)
    total = collection.count()

    paper_chunk_counts = {}
    if total > 0:
        # Get all metadata
        results = collection.get(include=["metadatas"])
        for meta in results.get("metadatas", []):
            pid = meta.get("paper_id", "unknown")
            paper_chunk_counts[pid] = paper_chunk_counts.get(pid, 0) + 1

    return {
        "total_chunks": total,
        "papers_indexed": list(paper_chunk_counts.keys()),
        "paper_chunk_counts": paper_chunk_counts,
        "total_papers": len(paper_chunk_counts),
    }


def collection_exists(collection_name: str = COLLECTION_NAME) -> bool:
    """Return True if the collection exists and has at least one document."""
    try:
        collection = get_collection(collection_name)
        return collection.count() > 0
    except Exception:
        return False


def reset_collection(collection_name: str = COLLECTION_NAME) -> None:
    """
    Delete and recreate the collection.
    WARNING: Destroys all indexed data.
    """
    client = get_chroma_client()
    try:
        client.delete_collection(collection_name)
        logger.warning(f"Collection '{collection_name}' deleted.")
    except Exception:
        pass
    # Recreate on next call to get_collection()
    get_collection.cache_clear() if hasattr(get_collection, "cache_clear") else None
    logger.info(f"Collection '{collection_name}' will be recreated on next access.")
