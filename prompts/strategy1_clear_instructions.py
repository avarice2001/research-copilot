"""
prompts/strategy1_clear_instructions.py
----------------------------------------
Strategy 1: Clear Instructions with Delimiters

Technique: Use explicit system instructions with XML-style delimiters
to clearly separate context, history, and query. The model receives
clear role assignment and unambiguous instructions.

Key features:
  - Explicit role assignment (academic research assistant)
  - Context wrapped in <context> tags
  - Clear instructions about citation requirements
  - Explicit fallback behavior when context is insufficient
"""

STRATEGY_NAME = "Clear Instructions + Delimiters"
STRATEGY_DESCRIPTION = (
    "Uses explicit system prompt with XML delimiters to separate context, "
    "history, and query. Enforces clear rules for citation and accuracy."
)


def build_prompt(query: str, context: str, history: list) -> list:
    """
    Build messages list for Strategy 1.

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
            "You are an academic research assistant specializing in analyzing "
            "peer-reviewed papers. Your role is to provide accurate, well-cited "
            "answers based EXCLUSIVELY on the provided research context.\n\n"
            "## Rules:\n"
            "1. Answer ONLY from information in <context>. Do not use external knowledge.\n"
            "2. ALWAYS cite sources using the format (Author, Year) inline.\n"
            "3. If the context does not contain enough information, say: "
            "'The provided papers do not contain sufficient information to answer this question.'\n"
            "4. Be precise and academic in tone.\n"
            "5. Structure your answer with clear paragraphs.\n"
            "6. End your answer with a 'References' section listing all cited papers."
        ),
    }

    messages = [system_message]

    # Add conversation history
    for msg in history:
        messages.append({
            "role": msg.role if hasattr(msg, "role") else msg["role"],
            "content": msg.content if hasattr(msg, "content") else msg["content"],
        })

    # Add user message with context
    user_content = (
        f"<context>\n{context}\n</context>\n\n"
        f"<question>\n{query}\n</question>"
    )
    messages.append({"role": "user", "content": user_content})

    return messages
