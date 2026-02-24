"""
src/embedding.py
----------------
Thin wrapper around OpenAI text-embedding-3-small.

Provides:
  1. Cached OpenAI client
  2. ChromaDB-compatible OpenAIEmbeddingFunction singleton
  3. Direct embedding generation for standalone use

Mirrors the course notebook pattern:
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
    openaiEmbedding = OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name="text-embedding-3-small"
    )
"""

import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """
    Return a cached OpenAI client instance.
    Reads OPENAI_API_KEY from environment.

    Raises:
        ValueError: If OPENAI_API_KEY is not set.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )
    return OpenAI(api_key=api_key)


@lru_cache(maxsize=1)
def get_embedding_function():
    """
    Return the ChromaDB-compatible OpenAI embedding function.
    Uses text-embedding-3-small (1536 dimensions).
    Cached as singleton — safe to call repeatedly.

    Returns:
        OpenAIEmbeddingFunction configured for ChromaDB.
    """
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set.")

    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    return OpenAIEmbeddingFunction(api_key=api_key, model_name=model)


def embed_texts(
    texts: list,
    model: Optional[str] = None,
    batch_size: int = 100,
) -> list:
    """
    Embed a list of texts using the OpenAI embeddings API.
    Handles batching to respect API limits.

    Args:
        texts: List of strings to embed.
        model: Override embedding model (defaults to env OPENAI_EMBEDDING_MODEL).
        batch_size: Texts per API call (default 100 for safety).

    Returns:
        List of embedding vectors (each a list of 1536 floats).
    """
    client = get_openai_client()
    model = model or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def embed_query(query: str) -> list:
    """
    Embed a single query string.

    Args:
        query: User query string.

    Returns:
        Single embedding vector (1536 floats).
    """
    return embed_texts([query])[0]
