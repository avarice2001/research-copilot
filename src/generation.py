"""
src/generation.py
-----------------
LLM response generation using GPT-4o.

Connects:
  - Retrieved chunks (context)
  - Prompt strategy (1-4)
  - Conversation history (memory)
  -> Generates answers with APA citations and performance metrics.
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

from src.embedding import get_openai_client
from src.retrieval import RetrievedChunk, format_context_for_prompt

load_dotenv()

logger = logging.getLogger(__name__)

CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
MAX_TURNS = int(os.getenv("MAX_CONVERSATION_TURNS", "20"))


@dataclass
class GenerationResult:
    """Result from a single RAG generation call."""
    answer: str
    citations: list          # List of APA citation strings used
    strategy_name: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    chunks_used: list        # List of RetrievedChunk objects
    raw_response: Optional[dict] = None   # Full JSON if strategy 2


@dataclass
class ConversationMessage:
    """A single turn in the conversation."""
    role: str    # "user" or "assistant"
    content: str


# ── Public API ─────────────────────────────────────────────────────────────


def generate_response(
    query: str,
    chunks: list,
    history: list = None,
    strategy: int = 1,
    model: Optional[str] = None,
) -> GenerationResult:
    """
    Generate a response using the specified prompt strategy.

    Args:
        query: User question.
        chunks: Retrieved RetrievedChunk objects from retrieval.py.
        history: List of ConversationMessage (conversation memory).
        strategy: Prompt strategy 1-4 (default: 1).
        model: Override chat model.

    Returns:
        GenerationResult with answer, citations, and metrics.
    """
    from prompts import strategy1_clear_instructions as s1
    from prompts import strategy2_json_output as s2
    from prompts import strategy3_few_shot as s3
    from prompts import strategy4_chain_of_thought as s4

    strategy_map = {1: s1, 2: s2, 3: s3, 4: s4}
    strat_module = strategy_map.get(strategy, s1)

    history = history or []
    model = model or CHAT_MODEL

    # Truncate history to avoid token overflow
    if len(history) > MAX_TURNS * 2:
        history = history[-(MAX_TURNS * 2):]

    context = format_context_for_prompt(chunks)
    messages = strat_module.build_prompt(query, context, history)

    client = get_openai_client()
    start = time.time()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
        )
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise

    latency = time.time() - start
    usage = response.usage

    raw_content = response.choices[0].message.content
    answer, raw_response = _parse_answer(raw_content, strategy)

    # Collect unique citations from used chunks
    seen_ids = set()
    citations = []
    for chunk in chunks:
        if chunk.paper_id not in seen_ids:
            citations.append(chunk.apa_citation)
            seen_ids.add(chunk.paper_id)

    return GenerationResult(
        answer=answer,
        citations=citations,
        strategy_name=strat_module.STRATEGY_NAME,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        latency_seconds=latency,
        chunks_used=chunks,
        raw_response=raw_response,
    )


def build_history(messages: list) -> list:
    """
    Convert a list of dicts {"role": ..., "content": ...} into
    ConversationMessage objects for generate_response.
    """
    return [ConversationMessage(role=m["role"], content=m["content"]) for m in messages]


# ── Private helpers ─────────────────────────────────────────────────────────


def _parse_answer(raw_content: str, strategy: int) -> tuple:
    """
    Parse the raw LLM response based on strategy.

    Returns:
        (answer_text: str, raw_response: dict or None)
    """
    if strategy == 2:
        # Strategy 2 returns structured JSON
        try:
            # Strip markdown code fences if present
            content = raw_content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            parsed = json.loads(content)
            answer = parsed.get("answer", raw_content)
            return answer, parsed
        except json.JSONDecodeError:
            return raw_content, None
    else:
        return raw_content, None
