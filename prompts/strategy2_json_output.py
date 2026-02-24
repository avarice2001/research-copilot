"""
prompts/strategy2_json_output.py
----------------------------------
Strategy 2: Structured JSON Output

Technique: Request a structured JSON response with defined schema.
Enables programmatic processing of answers, citations, confidence
scores, and key concepts for the UI.

Key features:
  - Explicit JSON schema in the prompt
  - Confidence score for epistemic transparency
  - Key concepts extraction for dashboard
  - Source list for citation display
  - Limitations field for intellectual honesty
"""

STRATEGY_NAME = "Structured JSON Output"
STRATEGY_DESCRIPTION = (
    "Requests a structured JSON response with answer, citations, "
    "confidence score, key concepts, and limitations. Enables "
    "programmatic processing and richer UI display."
)

JSON_SCHEMA = """{
  "answer": "Your complete answer here (1-3 paragraphs)",
  "citations": [
    {"author_year": "(Author, Year)", "title": "Paper title", "relevance": "Why this source is relevant"}
  ],
  "confidence": 0.85,
  "key_concepts": ["concept1", "concept2", "concept3"],
  "limitations": "What information is missing or uncertain"
}"""


def build_prompt(query: str, context: str, history: list) -> list:
    """
    Build messages list for Strategy 2 (JSON output).

    Args:
        query: User question.
        context: Formatted retrieved chunks string.
        history: List of ConversationMessage objects.

    Returns:
        List of message dicts for OpenAI chat completion.
    """
    system_message = {
        "role": "system",
        "content": (
            "You are an academic research assistant. You MUST respond with valid JSON only.\n\n"
            "## Required JSON Schema:\n"
            f"```json\n{JSON_SCHEMA}\n```\n\n"
            "## Rules:\n"
            "1. Respond ONLY with valid JSON — no markdown, no extra text.\n"
            "2. Base your answer ONLY on the provided context.\n"
            "3. confidence: float from 0.0 (no info) to 1.0 (fully supported by context).\n"
            "4. key_concepts: 3-5 technical terms central to the answer.\n"
            "5. limitations: note missing information or scope constraints.\n"
            "6. If context is insufficient, set confidence below 0.3 and explain in limitations."
        ),
    }

    messages = [system_message]

    # Add conversation history (only last 2 turns to keep tokens low for JSON mode)
    recent_history = list(history)[-4:] if len(history) > 4 else history
    for msg in recent_history:
        messages.append({
            "role": msg.role if hasattr(msg, "role") else msg["role"],
            "content": msg.content if hasattr(msg, "content") else msg["content"],
        })

    user_content = (
        f"Research context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Respond with JSON only."
    )
    messages.append({"role": "user", "content": user_content})

    return messages
